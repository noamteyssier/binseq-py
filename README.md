# BINSEQ for Polars

Experimental Python bindings for reading and writing local
[BINSEQ](https://github.com/noamteyssier/binseq) CBQ files with Polars. The
distribution and import name `binseq` are provisional.

- **Lazy scans** decode only the columns a query uses, with paired reads on one row.
- **Indexed fetch** retrieves sparse records by ID without a full scan.
- **Sequence features** compute GC content and literal hits over read
  windows, either as Polars expressions or during the scan.
- **Grep** matches literal, regex and fuzzy IUPAC patterns across segments.
- **Writers** save DataFrames or stream LazyFrames to CBQ v2.

The reader supports CBQ v1 and v2. The writer produces v2, which needs
BINSEQ 0.12.0 or later to read.

## Documentation

The guide and API reference are at
<https://noamteyssier.github.io/binseq-py/>. To build them locally, see
[Development](#development).

## Quick start

Run from the repository root after [building](#development).

```python
import binseq
import polars as pl

reads = binseq.scan_cbq("tests/data/subset.cbq")
hits = reads.filter(binseq.grep("sequence_1", "CGGTATTG", max_edits=1))
print(
    hits.select(
        pl.len().alias("reads"),
        binseq.gc_fraction("sequence_1").mean().alias("mean_gc"),
    ).collect()
)
```

## Count records per pattern

For a full-file count, pass a CBQ path and sequence column names directly
to `count_patterns_streaming`. Rust searches decoded blocks in parallel
without creating intermediate Polars columns. Keep the file unchanged
while counting. Pass a filtered LazyFrame or a target expression to use
Polars batches instead. Both paths search case-sensitive literals together
using Aho-Corasick. As with `bqtools grep -x -P`, a pattern counts once per
record even if it appears repeatedly or in both mates. Different patterns
can overlap. Results preserve library order, duplicates and zero counts.

```python
library = pl.DataFrame({"id": ["p1", "p2"], "sequence": ["CGGT", "ACGC"]})
targets = ["sequence_1", "sequence_2"]
counts = binseq.count_patterns_streaming(
    "tests/data/subset.cbq", targets, library["sequence"], names=library["id"]
)
print(counts)  # name, pattern, count
```

For inputs that fit in memory, pass `count_patterns` directly to `select`.
The selection can materialize all target columns even with the streaming
engine. Both APIs accept expressions and optional string names.

```python
query = reads.select(binseq.count_patterns(targets, library["sequence"]))
assert query.collect().equals(counts.drop("name"))
```

## Group matches and join library metadata

`match_patterns` returns one list of zero-based library row IDs per record.
IDs appear in library order. Each ID occurs at most once, even when the same
literal appears in both mates. Duplicate library entries have separate IDs.
Assign IDs before matching and keep that library order for the join.

```python
indexed = library.with_row_index("pattern_id")
hits = (
    reads.filter(binseq.grep("sequence_1", "^CGG"))
    .select("record_id", binseq.match_patterns(targets, indexed["sequence"]))
    .explode("pattern_id", empty_as_null=False)
)
summary = (
    indexed.lazy()
    .join(hits.group_by("pattern_id").len(), on="pattern_id",
          how="left", maintain_order="left")
    .with_columns(pl.col("len").fill_null(0).alias("count"))
    .select("id", "sequence", "count")
)
print(summary.collect(engine="streaming"))
```

An unmatched record produces an empty list. Exploding with
`empty_as_null=False` skips those records. The left join restores library
entries with zero hits. For per-sample counts, retain the sample column in
`select` and group by both sample and pattern ID. For weighted counts,
retain a weight column and use `.agg(pl.col("weight").sum())`.

## Development

Development requires a sibling `../binseq` checkout of the Rust 0.12.0 API
(`dev-0.12.0` at `a688d97` or later), Rust 1.98+ and Python 3.11+.

```sh
uv sync                        # build the extension and install dev tools
uv run pytest -q
uv run ruff check && uv run ruff format --check && uv run ty check
uv run pdoc -d google binseq   # serve the docs at http://localhost:8080
```

uv rebuilds the extension when `Cargo.toml` or `src/` changes. After
changing the sibling `../binseq` crate, run `uv sync --reinstall-package binseq`.

The Python source lives in `python/binseq`, and the guide is the `binseq`
module docstring. The tests run every Python block in this README and the
guide, plus the docstring examples.

From clean checkouts, run `uv run python scripts/check_sdist.py` to compare
wheels built directly and from the source distribution. It checks file lists
and Python sources, installs the rebuilt wheel into a temporary directory,
and runs the suite there.
The current source distribution bundles the sibling Rust dependency, which
can include untracked files. Keep development archives local.

See [bench/README.md](bench/README.md) for benchmarks.
