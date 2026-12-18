# BINSEQ for Polars

Development requires a sibling `../binseq` checkout of the Rust 0.12.0 API (this branch needs `feat/cbq-indexed-reads`) and Rust 1.98+. The Python distribution and import name `binseq` are provisional.

These experimental Python bindings read and write local CBQ files. Build from the repository
checkout with Rust and Python 3.11+ installed.

```sh
cd ~/dev/binseq-py
uv venv
source .venv/bin/activate
uv pip install maturin pytest 'polars>=2.2,<2.3' 'pyarrow>=15.0.2,<27'
maturin develop --release
python -m pytest -q
```

The Python source lives in `python/binseq`. Re-run `maturin develop --release`
after upgrading an existing development checkout to this layout. The import
name is unchanged. The reader supports CBQ v1 and v2. The writer produces v2
even when copying v1. Upgrade downstream Rust readers to BINSEQ 0.12.0 before
using these outputs. BINSEQ 0.11.0 cannot read CBQ v2.

From clean checkouts, run `python scripts/check_sdist.py` with the
development environment active to compare wheels built directly and from
the source distribution. It checks file lists and Python sources, installs
the rebuilt wheel into a temporary directory, and runs the suite there.
The current source distribution bundles the sibling Rust dependency, which
can include untracked files. Keep development archives local.

## Query a CBQ file

Run from the project root.

```python
import binseq
import polars as pl

reads = binseq.scan_cbq("tests/data/subset.cbq")
print(reads.collect_schema())

summary = (
    reads.filter(pl.col("length_2") >= 75)
    .group_by("length_1")
    .agg(
        pl.len().alias("pairs"),
        binseq.gc_fraction("sequence_2").mean().alias("mean_gc"),
    )
)
print(summary.explain())
print(summary.collect())
```

`scan_cbq` reads the file header and metadata to discover the schema. Each
execution opens a new reader. `read_cbq` eagerly collects the entire file.
`gc_fraction` builds a Polars expression and accepts a column name or expression.
It counts G and C case-insensitively, includes ambiguous bases in the denominator,
and returns null for an empty read. The example averages per-read fractions.

## Fetch records by ID

Use `fetch_cbq` for a sparse selection from one unchanged local file.
The result is an eager DataFrame in request order, including duplicates.
Omit `columns` to retrieve all fields.

```python
import binseq

rows = binseq.fetch_cbq(
    "tests/data/subset.cbq", [20000, 7, 20000], columns=["record_id", "sequence_1"]
)
assert rows["record_id"].to_list() == [20000, 7, 20000]
```

IDs are zero-based ordinals. Rewriting a file regenerates them, so keep the
source revision with saved selections. Out-of-range IDs raise `IndexError`.
The reader decodes each selected block once and skips unrequested attributes
except for decoding dependencies. Scattered IDs can touch every block.
Use `scan_cbq` for dense queries or to stream results.

## Schema

One row represents one CBQ record. Segment suffixes start at 1 in file order.
A pair stays on one row, and additional segments use suffixes 3, 4, and so on.

| Column | Polars type | Meaning |
| --- | --- | --- |
| record_id | UInt64 | Zero-based position in this CBQ file |
| flag | UInt64 | Record flag, when stored |
| length_1 | UInt32 | Base count from sequence lengths |
| sequence_1 | String | Decoded sequence, expected to be ASCII |
| quality_1 | Binary | Quality bytes as stored, when present |
| header_1 | Binary | Header bytes as stored, when present |
| tags | Binary | Raw SAM/BAM auxiliary bytes, empty for untagged records |

## How the scan works

Polars sends the projected columns to the Python I/O plugin. The PyO3 extension
maps them to CBQ attributes and calls `Reader::set_decode`. A length histogram
requires only sequence lengths. Selecting one mate's sequence decompresses the
sequence attribute shared by all segments and its dependencies. Only the
requested mate is exported.

The streaming reader reads compressed blocks sequentially. Rust releases the GIL
while decoding and packing Arrow-compatible column buffers. Buffers are copied
into Python bytes and passed through PyArrow, avoiding Python objects per read.
Polars evaluates pushed filters on decoded batches. A pushed row limit can stop
the scan early, which also skips validation of the remaining blocks and trailer.

The ordinary scan is sequential and copies projected values. It cannot skip
blocks by predicate. The Polars I/O plugin interface is unstable, so the dependency
range targets the tested 2.2 series.

## Compute features on a sequence window

```python
window = binseq.segment(1).slice(8, 32)
features = binseq.expr(gc=window.gc_fraction(), hit=window.contains("ACGT"))
hits = (
    reads.select("record_id", features.alias("features"))
    .unnest("features")
    .filter(pl.col("hit"))
    .select("record_id", "gc")
)
assert hits.collect(engine="streaming").height == 1594
```

`segment(1)` refers to the String column `sequence_1`. Slices take a
nonnegative character offset and an optional length, relative to the
current view. A short read gives a shorter window. The literal search is
case-sensitive. Empty windows give false and null GC. Null inputs give a
Struct with two null fields. GC uses the same byte denominator as
`gc_fraction`, which counts bases for ASCII sequences.

`expr` produces a standard Polars Struct expression with fields in keyword
order. Use `window.contains("ACGT").to_polars()` for a single predicate.
These expressions also work on DataFrames and Parquet scans. Polars
decides how to evaluate them after reading the input columns.

### Project features directly from CBQ

```python
projected = binseq.scan_features(
    "tests/data/subset.cbq",
    {"gc": window.gc_fraction()},
    where=window.contains("ACGT"),
)
assert projected.collect().equals(hits.collect())
```

`scan_features` opens a new lazy source with the original UInt64
`record_id` and the named scalar columns. Use an empty mapping for IDs
alone. The optional `where` accepts one literal `contains` predicate and
runs before any subsequent Polars filters or slices. Additional Polars
expressions work on the projected columns. Use `scan_cbq` when you need
original sequence, quality or other record columns.

The reader visits each record once and shares windows between requested
features. It validates requested strings before discarding a row and
computes GC only on retained rows. Duplicate features share output
buffers. Empty windows produce null GC and false hits.

`scan_features` defaults to sequential decoding. It returns a batch after
`batch_blocks` blocks (default 8) or at the first block boundary after 8,192
output rows, whichever comes first. Pass `threads=4` to try parallel
decoding for larger files. It memory-maps a stable local file, checks
block counts against the index and processes up to `batch_blocks` blocks
in parallel, restoring input order before delivering the results. Workers
finish each group before Python receives it. The index stays in memory
and the current Rust range API walks it for each group. Many small blocks
can make that expensive. Each active worker needs its own decode buffers.
Use one thread when running many scans concurrently.

Pushed row limits and one-block batches use the sequential path, so a
short preview can stop without checking the rest of the file. A global
sort or full collect can still retain all output rows in Polars.

Use `projected.explain()` for the requested scan options. Set the Python
logger `binseq.features` to DEBUG to see the actual projection, unique
views, requested CBQ attribute, pushed limit and buffer bytes sent to
Python per output batch. Byte counts exclude Python object overhead
and subsequent Polars allocations. See the [window benchmarks](bench/README.md#window-query)
for timings, memory measurements and a per-attribute I/O example.

## Compose grep expressions

`grep` returns a Polars Boolean expression. Each call compiles a set of
patterns for one or more target columns. Use separate calls for different
targets, search windows, or edit budgets.

```python
from binseq import grep

r1 = grep("sequence_1", "CGGTATTG", max_edits=1)
r2 = grep("sequence_2", "ACGCGGTT", max_edits=1)
prefix = grep(pl.col("sequence_1").str.slice(0, 12), "^CGG[TA]")
either = grep(["sequence_1", "sequence_2"], ["CGGT", "ACGC"], how="any")

print(reads.filter(r1 & r2).select(pl.len()).collect())  # 283 pairs
print(reads.filter((prefix | r2) & ~r1).select("record_id").head(5).collect())
print(reads.select(either.sum().alias("hits"), either.mean().alias("fraction")).collect())
```

- The default `how="all"` requires every pattern to occur somewhere in the row.
  Different segments may satisfy different patterns. A single match cannot cross
  a segment boundary. Empty and null targets are skipped.
- Auto mode uses Aho-Corasick for uppercase ACGT literals and Rust byte regexes
  otherwise. Set `mode="fixed"` to search literal text including punctuation.
  Binary headers are supported, for example `grep("header_1", "^LH00181:")`.
  Use `rc=True` to reverse complement uppercase ACGT patterns before searching.
- Setting `max_edits` selects Sassy's forward IUPAC matcher. Explicit
  `mode="fuzzy"` defaults to one edit. Each set needs equal-length patterns
  of 1–64 bases with fewer edits than bases. Use separate expressions for
  different lengths. Set `inexact=True` to skip zero-cost hits or override
  the default `max_n_frac` of edits divided by pattern length.
- The Python adapter uses Polars `map_batches` and copies Arrow buffers into
  bytes. Rust releases the GIL, scans the batch, and returns a packed Boolean
  bitmap. The process caches up to 32 compiled pattern sets. Separate calls
  can make separate passes over the same column. Results indicate presence
  per record and do not include alignment coordinates or hit multiplicity.

## Inspect a file

`info = binseq.inspect_cbq(path)` reads the header, metadata and embedded
index. Use `info.version`, `info.num_segments`, `info.num_records`,
`info.num_blocks`, `info.has_headers`, `info.has_qualities`, `info.has_flags`
and `info.metadata` without decoding records. Inspection requires an intact
index. It cannot detect corruption inside compressed record data.

## CBQ output schema

Supply 1–255 contiguous String columns `sequence_1` through `sequence_N`.
Optional Binary `header_N` and `quality_N` groups must each cover all segments
when present. Use UInt64 `flag` and Binary `tags` for record attributes.
Empty tag bytes mean no tags. Omitted headers, qualities and flags stay
absent. The reader always exposes a tags column. Nulls are rejected.
Select the desired columns explicitly after analysis since extra columns
are rejected. UInt64 `record_id` and UInt32 `length_N` are accepted but
regenerated from output order and edited sequences.

Metadata is an explicit string mapping. Copy `inspect_cbq(path).metadata`
and remove stale statistics after filtering. Update zero-based labels
such as `segment.0` when selecting or reordering segments. Numeric labels
outside the output segment range are rejected.

## Write a DataFrame

```python
sample = reads.filter(r1 & r2).head(100).collect()
binseq.write_cbq(sample, "sample.cbq", metadata={"sample": "hits"})
```

Sequences must be ASCII. BINSEQ normalizes lowercase a/c/g/t to uppercase.
Empty sequences are allowed and each quality must match its sequence length.
Supply valid SAM/BAM auxiliary bytes for tags. Output uses CBQ v2 and the
upstream codec defaults. The writer finishes the index in a temporary sibling
file before publishing. To replace an existing file pass `overwrite=True`.

## Stream a LazyFrame

```python
info = binseq.inspect_cbq("tests/data/subset.cbq")
binseq.sink_cbq(reads.filter(r1 & r2), "hits.cbq", metadata=info.metadata)
print(binseq.inspect_cbq("hits.cbq").num_records)  # 283
```

The sink requests ordered batches of 8,192 rows and uses the same writer
and overwrite policy as `write_cbq`. Keep all stored fields for a lossless
copy. A projection that drops a field omits it from the output. Polars
may buffer additional data for operations such as global sorts.

For bqtools compatibility use `metadata={"segments": "R1,R2"}` for a
paired file. Supply one unique, file-safe label per segment in order.
