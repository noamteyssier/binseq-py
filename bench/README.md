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
the hits. The driver checks SHA-256 over ordered UInt64 IDs then Float64 GC
values in native byte order outside the timed region.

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
