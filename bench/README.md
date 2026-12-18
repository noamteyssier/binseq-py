# Local CBQ benchmark

Install the release wheel in a virtual environment. From the repository
root run `BQTOOLS=../bqtools/target/release/bqtools python bench/run.py`
on Linux with GNU time. The executable needs fuzzy search enabled.

[Raw measurements](results.csv) use 1, 8 and 32 copies of the paired
24,893-record subset, re-encoded by bqtools cat. Each task runs once in
a fresh process. Wall time includes startup and imports. Peak RSS is
reported in KiB and throughput counts input records per second.
These short runs are illustrative and sensitive to startup and caching.

| Input records | Full collect peak MiB | Filter and sink peak MiB |
| ---: | ---: | ---: |
| 24,893 | 170 | 196 |
| 199,144 | 267 | 200 |
| 796,576 | 612 | 190 |

The sink kept 780,640 of 796,576 records matching CGGT on either mate,
using ordered batches of 8,192 rows. The full scan materialized the
entire table. The length task sums length_2. The exact and fuzzy tasks
count CGGTATTG on either mate, with one edit for fuzzy. Python and
bqtools agreed on 512 exact and 12,256 fuzzy matches at the largest size.
Only those two tasks have matching CLI comparisons.

Measured on Linux x86-64, AMD Ryzen 7 7700X, four Polars, Rayon and
bqtools threads. CPython 3.13.11, Polars 2.2.0, PyArrow 26.0.1,
binseq-py f0cb2b4, Rust 1.100.1 targeting generic x86-64, BINSEQ
17d8be7, bqtools 0.7.0 from the local b0c82f8 checkout.

## Window query

Run `python bench/window.py tests/data/subset.cbq` with a release wheel.
Use `--segment 2` for a dense selection or `--needle ACGTACGT` for a rare one.
The plain Polars plan computes both features as a Struct. The filter-first
plan computes GC after selecting hits. Each plan runs in a fresh process
with four Polars and Rayon threads by default. Cold wall time includes
startup through first streaming collect. Warm time is the median of five
subsequent collects of the same plan. This does not evict filesystem caches.
Peak RSS covers the process including validation. Each collect materializes
the hits and hashes the ordered UInt64 IDs and Float64 GC values outside
the timed region. With `--stream`, consume ordered batches of 8,192 rows
and include hashing in the time. The digest is SHA-256 of the concatenated
SHA-256 digests of the two columns in native byte order, independent of
batch boundaries. A mismatch stops the benchmark.

The input is one String column, `sequence_1` by default. Take up to 32
characters from zero-based offset 8. GC counts G, C, g and c divided by
window byte length, matching `gc_fraction`. Search for the case-sensitive
nonempty literal ACGT. Each row returns a valid Struct with fields
`gc: Float64` and `hit: Boolean`. Null input gives two null fields.
Empty and out-of-range windows give null GC and false. Both operations
are deterministic, independent of order and batch boundaries, and retain
no state between rows. Filter on hit, keeping original `record_id: UInt64`
and GC in input order. The paired sample gives 1,594 hits on segment 1
and 24,172 on segment 2. The short v2 sample gives an empty typed table.
See `tests/test_window.py` for the independent row oracle and fixture hashes.

### Comparing window execution paths

[Measurements](window-results.csv) use the Linux hardware and versions
above, binseq-py 24d9283 built from the source distribution with BINSEQ
17d8be7. The CSV records the configured thread budget, with one CBQ reader
thread except for `parallel`. Use `--repeat 7` to match these runs.
Recreate the scaled inputs from the project root in an empty output directory
or choose fresh filenames.

```python
import binseq as bq
import polars as pl

frame = bq.read_cbq("tests/data/subset.cbq")
for copies in (1, 8, 32, 128):
    bq.sink_cbq(pl.concat([frame.lazy()] * copies), f"in{copies}.cbq")
```

```sh
python bench/window.py in32.cbq --repeat 7
python bench/window.py in32.cbq --repeat 7 --batch-blocks 16 --methods reader parallel
python bench/window.py in128.cbq --repeat 7 --stream --segment 2 --methods reader parallel
```

The 32-copy input has 796,576 records, 222 blocks and 51,008 hits on the
first segment. All paths produced identical rows. The reader-all plan
exports both feature columns for all rows and filters them in Polars.
The other two native plans use the same reader predicate and only export
the IDs and GC values of hits.

| Method | Cold ms | Warm ms | Input M records/s warm | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| polars | 181.5 | 66.6 | 11.96 | 171 |
| filter-first | 218.8 | 99.1 | 8.04 | 165 |
| reader-all | 192.9 | 73.0 | 10.92 | 152 |
| reader | 171.6 | 54.9 | 14.51 | 140 |
| parallel | 146.3 | 26.9 | 29.62 | 190 |

On the original 24,893-record sample, sequential reader time was 2.06 ms
warm versus 3.28 ms with four threads. With one block per batch both use
the sequential path. Parallelism trades extra reader buffers and index
access for throughput. Hit density matters too. For the second segment,
773,504 of 796,576 rows matched and warm collect took 72.3 ms in Polars,
71.4 ms in the sequential reader and 32.0 ms in parallel.

Dense streaming output with a fixed eight-block group gave the following
process peaks. The larger parallel RSS includes file-backed pages of the
memory map. The index scales with the number of blocks. Only the active
group of decoded results is bounded by the batch setting. Polars can
buffer additional batches downstream.

| Input rows | Hits | Sequential MiB | Parallel MiB | Sequential ms | Parallel ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24,893 | 24,172 | 174 | 188 | 2.6 | 1.8 |
| 199,144 | 193,376 | 172 | 199 | 17.8 | 9.7 |
| 796,576 | 773,504 | 178 | 215 | 72.6 | 39.1 |
| 3,186,304 | 3,094,016 | 179 | 270 | 292.0 | 145.8 |

### Accounting for bytes

Run `cargo run --release --locked --example window_io -- in32.cbq` to
inspect the directory and count bytes returned by file reads during a
separate sequential sequence scan. The format's raw sizes describe codec
inputs. Sequences are still packed at that stage. A v1 header column has
no recorded raw length. Read counts include buffering and the index and
exclude the separate memory-mapped inspection. Filesystem caching affects
physical disk traffic.

For in32.cbq, sequence lengths, packed bases and non-ACGT positions occupied
14,659,077 stored bytes and 36,256,513 raw bytes. The reader read
18,043,801 bytes and expanded both mates to 93,995,968 sequence bytes.
Exporting IDs and the first mate requires 35,051,120 bytes, including
large-binary offsets. Projecting only the 51,008 hits exports 816,128
bytes. Both still decode the shared sequence attribute.

## Sparse retrieval

Run `POLARS_MAX_THREADS=4 python bench/fetch.py in128.cbq` against a file
made from 128 copies of subset.cbq. The script verifies identical ID and
sequence columns, then reports median wall time over five warm calls.
The scan baseline applies a Polars membership filter over the projected
file. Both cases use 512 ascending unique IDs.

On Linux x86-64 with a local CPython 3.13 release wheel and 3,186,304
records across 885 blocks, the middle cluster took 0.245 ms with fetch
and 282.249 ms with scan. Evenly spaced IDs took 62.419 ms with fetch
and 293.985 ms with scan. These measurements include Python conversion.
The benefit depends on how many blocks the selection touches.

## Exact pattern counts

Run `python bench/patterns.py reads.cbq patterns.txt` with an indexed CBQ
file and one unique literal per line. The benchmark compares direct CBQ
counting, LazyFrame streaming, `match_patterns` with a Polars group-by and
library join, and `bqtools grep -x -P` on R1. It checks
every pattern and count, rotates execution order and reports medians over
five fresh processes after one warmup. Wall time includes startup, reading
patterns and writing TSV. Set `THREADS` (default 4) and `BQTOOLS` to override
the thread count and executable. Requires GNU time.
