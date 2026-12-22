"""Read and write local CBQ files with Polars.

The reader supports CBQ v1 and v2. The writer always produces CBQ v2, which
needs BINSEQ 0.12.0 or later to read. Examples run from the repository root.

## API overview

Reading:

- `scan_cbq` scans one or more files lazily, decoding only the projected
  columns.
- `read_cbq` loads whole files eagerly.
- `fetch_cbq` fetches sparse records by zero-based ID.
- `inspect_cbq` reads counts and metadata without decoding records.

Sequence features:

- `gc_fraction` computes per-read GC content as a Polars expression.
- `revcomp` reverse complements sequences as a Polars expression.
- `segment` selects a sequence window. Its `Segment.gc_fraction` and
  `Segment.contains` features combine with `expr` into a Struct expression.
- `scan_features` computes window features during the CBQ scan.
- `grep` matches literal, regex or fuzzy IUPAC patterns across segments.
- `match_patterns` returns the matching pattern IDs for each record.
- `count_patterns` returns a lazy table of per-pattern record counts.
- `base_composition` counts bases at each position of a sequence column.

Mapping:

- `binseq.minibwa` maps reads to a genome. It needs the `binseq[minibwa]` extra.

Writing:

- `write_cbq` writes a DataFrame.
- `sink_cbq` streams a LazyFrame.
- `encode_cbq` converts FASTA/FASTQ files without going through Polars.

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
| tag_XX | String, Int64 or Float32 | SAM/BAM tag `XX`, null for records without it |
| tags_other | Binary | Raw SAM/BAM auxiliary bytes of the tags without a column |

## Query a CBQ file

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

`scan_cbq` reads the file header, metadata and first tags to discover the
schema. Each execution opens a new reader. `read_cbq` eagerly collects the
entire file.
`gc_fraction` builds a Polars expression and accepts a column name or expression.
It counts G and C case-insensitively, includes ambiguous bases in the denominator,
and returns null for an empty read. The example averages per-read fractions.

### How the scan works

Polars sends the projected columns to the Python I/O plugin. The PyO3 extension
maps them to CBQ attributes and calls `Reader::set_decode`. A length histogram
requires only sequence lengths. Selecting one mate's sequence decompresses the
sequence attribute shared by all segments and its dependencies. Only the
requested mate is exported.

Without a pushed row limit, the reader memory-maps an indexed file and
decodes groups of blocks in parallel on all cores, keeping file order.
Unindexed files, and scans with a pushed row limit, use a sequential
reader that combines consecutive small blocks until it reaches 8,192
records or 8 MiB of projected values at a block boundary. Rust releases the GIL
while decoding and packing Arrow-compatible column buffers. Buffers are copied
into Python bytes and passed through PyArrow, avoiding Python objects per read.
Polars evaluates pushed filters on decoded batches. A pushed row limit can stop
the scan early, which also skips validation of the remaining blocks and trailer.

For single-literal fixed greps on sequence columns joined by AND, Rust can
test each record before copying its sequence into Arrow. Polars applies
the other AND terms, and filters without such greps, in file order. The reader then
decodes the remaining projected attributes only for blocks with matches.
This saves work for sparse matches. Dense matches can require reading each
block twice. Keep the file unchanged during the scan. As with projection,
skipped attributes are not validated.

The Polars I/O plugin interface is unstable, so the dependency range targets
the tested 2.2 series.

## SAM/BAM tags

Each SAM/BAM tag has its own column, named after its key and sorted by it.
Type `Z` reads as String, the integer types as Int64 and `f` as Float32.

```python
tagged = binseq.scan_cbq("tests/data/launch-v2.cbq")
assert tagged.collect_schema()["tag_CB"] == pl.String
assert tagged.filter(pl.col("tag_CB") == "ACGT").collect().height == 6
```

The columns are inferred from the first 10,000 records of each file, rounded
up to whole blocks. Change that with `infer_tags_length`, or use `None` to read
whole files. `tags_other` keeps the remaining tags of each record as stored:
those first seen later, `A`, `H` and `B` tags, strings that are not UTF-8, and
keys with conflicting types.
A later value that does not fit its column raises an error.

Pass `tags={"CB": pl.String, "NM": pl.Int64}` to choose the columns yourself
and skip the inference. An `A` or `H` tag can be requested as String, but is
then written back as `Z`. Use `tags={}` for one raw Binary `tags` column.
`read_cbq` and `fetch_cbq` take the same options.

## Fetch records by ID

Use `fetch_cbq` for a sparse selection from one unchanged local file.
The result is an eager DataFrame in request order, including duplicates.
Omit `columns` to retrieve all fields.

```python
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

## Inspect a file

`info = binseq.inspect_cbq(path)` reads the header, metadata and embedded
index. Use `info.version`, `info.num_segments`, `info.num_records`,
`info.num_blocks`, `info.has_headers`, `info.has_qualities`, `info.has_flags`
and `info.metadata` without decoding records. Inspection requires an intact
index. It cannot detect corruption inside compressed record data.

## Threads

Scans, writes and `encode_cbq(threads=0)` share one thread pool, sized to
the available cores. Like `POLARS_MAX_THREADS`, set `BINSEQ_MAX_THREADS`
before importing `binseq` to cap it; `binseq.thread_pool_size()` reports
the size. Polars keeps its own pool for the expressions in a query.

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
and subsequent Polars allocations. See the
[window benchmarks](https://github.com/noamteyssier/binseq-py/blob/main/bench/README.md#window-query)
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

assert reads.filter(r1 & r2).select(pl.len()).collect().item() == 283
print(reads.filter((prefix | r2) & ~r1).select("record_id").head(5).collect())
print(reads.select(either.sum().alias("hits"), either.mean().alias("fraction")).collect())
```

- The default `how="all"` requires every pattern to occur somewhere in the row.
  Different segments may satisfy different patterns. A single match cannot cross
  a segment boundary. Empty and null targets are skipped.
- Auto mode uses fixed matching for uppercase ACGT literals and Rust byte regexes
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

## Write CBQ files

### Output schema

Supply 1–255 contiguous String columns `sequence_1` through `sequence_N`.
Optional Binary `header_N` and `quality_N` groups must each cover all segments
when present. Use UInt64 `flag` for record flags. Omitted headers, qualities
and flags stay absent. Nulls are rejected except in tag columns.
Select the desired columns explicitly after analysis since extra columns
are rejected. UInt64 `record_id` and UInt32 `length_N` are accepted but
regenerated from output order and edited sequences.

Metadata is an explicit string mapping. Copy `inspect_cbq(path).metadata`
and remove stale statistics after filtering. Update zero-based labels
such as `segment.0` when selecting or reordering segments. Numeric labels
outside the output segment range are rejected.

### Output tags

Name a column `tag_XX` to write tag `XX`. String columns are stored as `Z`,
integers as the smallest BAM integer type that holds the value, and Float32 or
Float64 as `f`. Values too large for these types are rejected. A null leaves the
tag out of that record, so `with_columns(tag_NM=None)` removes a tag.

```python
edited = tagged.with_columns(tag_BC=pl.col("tag_CB"), tag_NM=pl.lit(3)).drop("tag_CB")
binseq.sink_cbq(edited, "retagged.cbq")
assert binseq.read_cbq("retagged.cbq", tags={})["tags"][0] == b"BCZACGT\\0NMC\\x03"
```

A Binary `tags_other` or raw `tags` column, but not both, supplies further tags
as valid SAM/BAM auxiliary bytes. They come first in the record, followed by
the tag columns in order. A `tag_XX` column replaces that tag in the raw bytes,
also when it is null.

### Write a DataFrame

```python
sample = reads.filter(r1 & r2).head(100).collect()
binseq.write_cbq(sample, "sample.cbq", metadata={"sample": "hits"})
```

Sequences must be ASCII. Case is preserved, so soft-masked (lowercase)
bases round-trip exactly.
Empty sequences are allowed and each quality must match its sequence length.
Output uses CBQ v2 and the upstream codec defaults. The writer finishes the
index in a temporary sibling file before publishing. To replace an existing file pass `overwrite=True`.

### Stream a LazyFrame

```python
info = binseq.inspect_cbq("tests/data/subset.cbq")
binseq.sink_cbq(reads.filter(r1 & r2), "hits.cbq", metadata=info.metadata)
assert binseq.inspect_cbq("hits.cbq").num_records == 283
```

The sink requests ordered batches of 8,192 rows and uses the same writer
and overwrite policy as `write_cbq`. Keep all stored fields for a lossless
copy, except that typed tags can change order and integer width. A projection
that drops a field omits it from the output. Polars may buffer additional data for operations such as global sorts.

For bqtools compatibility use `metadata={"segments": "R1,R2"}` for a
paired file. Supply one unique, file-safe label per segment in order.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from operator import index
from pathlib import Path
import re

import polars as pl
import pyarrow as pa
from polars.io.plugins import register_io_source

from ._expr import Feature, Segment, _integer, expr, gc_fraction, revcomp, segment
from ._features import scan_features
from ._grep import (
    _push_literals,
    base_composition,
    count_patterns,
    grep,
    match_patterns,
)
from ._native import FilteredScan as _FilteredScan
from ._native import Scan as _Scan
from ._native import fetch as _fetch
from ._native import infer_tags as _infer_tags
from ._native import inspect as _inspect
from ._native import thread_pool_size
from ._write import _TAG_KEY, encode_cbq, sink_cbq, write_cbq

__all__ = [
    "encode_cbq",
    "thread_pool_size",
    "write_cbq",
    "sink_cbq",
    "CbqInfo",
    "inspect_cbq",
    "scan_cbq",
    "scan_features",
    "read_cbq",
    "fetch_cbq",
    "segment",
    "expr",
    "gc_fraction",
    "revcomp",
    "grep",
    "match_patterns",
    "count_patterns",
    "base_composition",
    "Segment",
    "Feature",
]

_TYPES = {
    "u64": (pl.UInt64, pa.uint64()),
    "u32": (pl.UInt32, pa.uint32()),
    "i64": (pl.Int64, pa.int64()),
    "f32": (pl.Float32, pa.float32()),
    "binary": (pl.Binary, pa.large_binary()),
    # Validate UTF-8 through a strict Polars cast before exposing strings.
    "str": (pl.String, pa.large_binary()),
}


def _frame(schema, size, buffers):
    columns = []
    for (name, kind), (valid, offsets, data) in zip(schema, buffers, strict=True):
        dtype, arrow_type = _TYPES[kind]
        parts = [None if valid is None else pa.py_buffer(valid)]
        if offsets is not None:
            parts.append(pa.py_buffer(offsets))
        parts.append(pa.py_buffer(data))
        array = pa.Array.from_buffers(arrow_type, size, parts)
        columns.append(pl.Series(name, array).cast(dtype))
    return pl.DataFrame(columns) if columns else pl.DataFrame(height=size)


def _tag_fields(paths, tags, infer_tags_length):
    """List the (key, kind) of each tag column, or None for one raw column."""
    if infer_tags_length is not None:
        _integer("infer_tags_length", infer_tags_length, 1, 2**63 - 1)
    if tags is None:
        return _infer_tags(paths, infer_tags_length)
    if not isinstance(tags, Mapping):
        raise TypeError("tags must map tag keys to Polars types")
    fields = []
    for key, dtype in tags.items():
        if not isinstance(key, str) or not re.fullmatch(_TAG_KEY, key):
            raise ValueError(f"invalid tag key {key!r}")
        kinds = [k for k in ("str", "i64", "f32") if _TYPES[k][0] == dtype]
        if not kinds:
            raise TypeError(f"tag {key} must be String, Int64 or Float32, got {dtype}")
        fields.append((key, kinds[0]))
    return sorted(fields) or None


def fetch_cbq(
    path: str | Path,
    record_ids: Iterable[int],
    *,
    columns: Iterable[str] | None = None,
    tags: Mapping[str, pl.DataType | type[pl.DataType]] | None = None,
    infer_tags_length: int | None = 10_000,
) -> pl.DataFrame:
    """Fetch records by ID in request order, retaining duplicates.

    IDs are zero-based ordinals in this exact file revision. Rewriting a
    file regenerates them. Each selected block is decoded once with the
    requested projection. Use `scan_cbq` for dense or streaming queries.

    Args:
        path: Local CBQ file.
        record_ids: Zero-based record IDs. Repeats are returned repeatedly.
        columns: Column names to return, from the `scan_cbq` schema.
            Defaults to all columns.
        tags: Tag keys mapped to `pl.String`, `pl.Int64` or `pl.Float32`,
            instead of inferring them. A key missing from the file gives a
            null column. Use `{}` for a single raw `tags` column.
        infer_tags_length: Records to infer the tag columns from, rounded
            up to whole blocks, or `None` for the whole file.

    Returns:
        An eager DataFrame with one row per requested ID.

    Raises:
        IndexError: An ID is outside the file.
        TypeError: `record_ids` is not an iterable of integers, or a type in
            `tags` is not supported.
        ValueError: `columns` contains duplicates or unknown names, a key in
            `tags` is invalid, or a tag does not fit its column.

    Example:
        >>> rows = fetch_cbq("tests/data/subset.cbq", [7, 7], columns=["record_id"])
        >>> rows["record_id"].to_list()
        [7, 7]
    """
    if isinstance(record_ids, (str, bytes)):
        raise TypeError("record_ids must be an iterable of integers")
    ids = []
    for value in record_ids:
        if isinstance(value, bool):
            raise TypeError("record_ids must be integers, not booleans")
        record_id = index(value)
        if not 0 <= record_id < 1 << 64:
            raise IndexError(f"record_id {record_id} outside UInt64 range")
        ids.append(record_id)
    if isinstance(columns, (str, bytes)):
        raise TypeError("columns must be an iterable of column names")
    names = None if columns is None else list(columns)
    if names is not None and len(set(names)) != len(names):
        raise ValueError("Duplicate CBQ columns")
    tagged = names is None or any(str(name).startswith("tag") for name in names)
    fields = _tag_fields([path] if tagged else [], tags, infer_tags_length)
    schema, buffers, size, order = _fetch(Path(path), ids, names, fields)
    if not schema:
        return pl.DataFrame(height=len(ids))
    frame = _frame(schema, size, buffers)
    return frame[order] if order else frame


def _filtered_frames(reader, predicate, fields, inputs, missing, names):
    columns = [(name, fields[name]) for name in inputs]
    extra = [(name, fields[name]) for name in missing]
    while batches := reader.next_batches():
        frames = [_frame(columns, n, buf) for n, buf in batches if n]
        if not frames:
            continue
        frame = pl.concat(frames)
        hits = frame if predicate is None else frame.filter(predicate)
        if not hits.height:
            continue
        if extra:
            # Filtering preserves the unique, increasing source ordinals.
            buffers = reader.gather(hits["record_id"].to_list())
            hits = hits.hstack(_frame(extra, hits.height, buffers))
        yield hits.select(names) if names else pl.DataFrame(height=hits.height)


def scan_cbq(
    source: str | Path | Iterable[str | Path],
    *,
    include_file_paths: str | None = None,
    tags: Mapping[str, pl.DataType | type[pl.DataType]] | None = None,
    infer_tags_length: int | None = 10_000,
) -> pl.LazyFrame:
    """Scan local CBQ files lazily, keeping all segments of a record on one row.

    The header and metadata are read up front to discover the schema. Each
    execution opens a new reader and decodes only the projected columns.
    Filters are applied to decoded batches and a pushed row limit can stop
    the scan early. Sequence filters may memory-map indexed files for
    parallel decoding. Keep the files unchanged during the scan.

    Several files are scanned in the given order and must share one schema:
    the same segments and stored fields. `record_id` restarts at zero in
    each file, so add `include_file_paths` to tell records apart.

    Each SAM/BAM tag found at the start of the files gets a typed `tag_XX`
    column: `Z` as String, integers as Int64 and `f` as Float32. Null means
    the record does not have the tag. All other tags stay in `tags_other`
    as raw bytes, including `A`, `H` and `B` tags and keys with conflicting
    types. An `A` or `H` tag requested as String is written back as `Z`.

    Args:
        source: Local CBQ v1 or v2 file, or several of them.
        include_file_paths: Name of a String column holding each record's
            source path, as given.
        tags: Tag keys mapped to `pl.String`, `pl.Int64` or `pl.Float32`,
            instead of inferring them. A key missing from the files gives a
            null column. Use `{}` for a single raw `tags` column.
        infer_tags_length: Records of each file to infer the tag columns
            from, rounded up to whole blocks, or `None` for whole files.

    Returns:
        A LazyFrame with `record_id`, `flag`, `length_N`, `sequence_N`,
        `quality_N`, `header_N`, `tag_XX` and `tags_other` columns, as
        stored in the files.

    Raises:
        TypeError: A type in `tags` is not supported.
        ValueError: No files are given, their schemas differ, a key in `tags`
            is invalid, or `include_file_paths` names an existing column.
            Collecting raises it for a tag that does not fit its column.

    Example:
        >>> reads = scan_cbq("tests/data/subset.cbq")
        >>> reads.select("record_id", "sequence_1").head(2).collect().height
        2
        >>> both = scan_cbq(["tests/data/subset.cbq"] * 2, include_file_paths="path")
        >>> both.group_by("path").len().collect()["len"].to_list()
        [49786]
    """
    paths = [source] if isinstance(source, (str, Path)) else list(source)
    if not paths:
        raise ValueError("scan_cbq needs at least one path")
    fields = _tag_fields(paths, tags, infer_tags_length)
    frames = [_scan_file(path, fields) for path in paths]
    schema = frames[0].collect_schema()
    for path, frame in zip(paths[1:], frames[1:]):
        if frame.collect_schema() != schema:
            raise ValueError(
                f"CBQ schema of {path} differs from {paths[0]}: "
                f"{dict(frame.collect_schema())} != {dict(schema)}"
            )
    if include_file_paths is not None:
        if include_file_paths in schema:
            raise ValueError(f"Column {include_file_paths!r} already exists")
        frames = [
            frame.with_columns(pl.lit(str(path)).alias(include_file_paths))
            for path, frame in zip(paths, frames)
        ]
    return frames[0] if len(frames) == 1 else pl.concat(frames)


def _scan_file(path: str | Path, tags: list[tuple[str, str]] | None) -> pl.LazyFrame:
    path = Path(path).absolute()
    fields = dict(_Scan(path, tags).schema())
    schema = {name: _TYPES[kind][0] for name, kind in fields.items()}

    def source(with_columns, predicate, n_rows, batch_size):
        names = list(schema) if with_columns is None else with_columns
        selected = [(name, fields[name]) for name in names]
        if n_rows is None:
            # Decode block ranges in parallel; a row limit stays sequential to stop early.
            inputs, missing = names or ["record_id"], []
            patterns, residual = [], predicate
            roots = set() if predicate is None else set(predicate.meta.root_names())
            if any(name.startswith("sequence_") for name in roots):
                inputs = ["record_id", *sorted(roots - {"record_id"})]
                missing = [name for name in names if name not in inputs]
                patterns, residual = _push_literals(predicate)
            try:
                filtered = _FilteredScan(path, inputs, missing, patterns, tags)
            except OSError:
                pass  # The sequential reader also supports unindexed files.
            else:
                yield from _filtered_frames(
                    filtered, residual, fields, inputs, missing, names
                )
                return

        reader = _Scan(path, tags)
        reader.project(names)
        while n_rows is None or n_rows > 0:
            batch = reader.next_batch(n_rows)
            if batch is None:
                break
            size, buffers = batch
            if n_rows is not None:
                n_rows -= size
            frame = _frame(selected, size, buffers)
            yield frame if predicate is None else frame.filter(predicate)

    return register_io_source(
        source, schema=schema, validate_schema=True, explain_name="CBQ"
    )


def read_cbq(
    source: str | Path | Iterable[str | Path],
    *,
    include_file_paths: str | None = None,
    tags: Mapping[str, pl.DataType | type[pl.DataType]] | None = None,
    infer_tags_length: int | None = 10_000,
) -> pl.DataFrame:
    """Load all records and attributes of local CBQ files.

    Equivalent to `scan_cbq(source, ...).collect()` with the same options.

    Args:
        source: Local CBQ v1 or v2 file, or several with one schema.
        include_file_paths: Name of a String column holding each record's
            source path, as given.
        tags: Tag columns to read, as in `scan_cbq`.
        infer_tags_length: Records to infer them from, as in `scan_cbq`.

    Returns:
        An eager DataFrame with the `scan_cbq` schema.
    """
    return scan_cbq(
        source,
        include_file_paths=include_file_paths,
        tags=tags,
        infer_tags_length=infer_tags_length,
    ).collect()


@dataclass(frozen=True)
class CbqInfo:
    """File attributes and counts from the embedded CBQ index.

    Attributes:
        version: CBQ format version, 1 or 2.
        num_segments: Sequences per record, such as 2 for paired reads.
        has_headers: Whether records store headers.
        has_qualities: Whether records store quality scores.
        has_flags: Whether records store flags.
        num_records: Total records in the file.
        num_blocks: Compressed blocks in the file.
        metadata: String key-value pairs stored in the header.
    """

    version: int
    num_segments: int
    has_headers: bool
    has_qualities: bool
    has_flags: bool
    num_records: int
    num_blocks: int
    metadata: dict[str, str]


def inspect_cbq(path: str | Path) -> CbqInfo:
    """Read the header, metadata and index without decoding records.

    Inspection requires an intact index. It cannot detect corruption inside
    compressed record data.

    Args:
        path: Local CBQ file.

    Returns:
        The file's attributes, counts and metadata.

    Example:
        >>> inspect_cbq("tests/data/subset.cbq").num_segments
        2
    """
    return CbqInfo(**_inspect(path))
