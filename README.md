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
