from collections.abc import Sequence
from functools import lru_cache, partial
from pathlib import Path
from typing import Literal

import polars as pl
import pyarrow as pa

from ._native import Matcher


@lru_cache(maxsize=32)
def _compile(patterns, mode, edits, inexact, max_n_frac):
    return Matcher(patterns, mode, edits, inexact, max_n_frac)


def _contains(series):
    column, literal = series
    pattern = literal.item()
    if column.dtype == pl.String:
        return column.str.contains(pattern, literal=True).fill_null(False)
    if column.dtype == pl.Binary:
        return column.bin.contains(pattern.encode()).fill_null(False)
    raise TypeError("Matching expects String or Binary columns")


def _literal(target, pattern):
    return pl.map_batches(
        [target, pattern], _contains, return_dtype=pl.Boolean, is_elementwise=True
    )


def _conjuncts(expr):
    children = expr.meta.pop()
    if len(children) == 2:
        right, left = children
        if expr.meta.eq(left & right):
            yield from _conjuncts(left)
            yield from _conjuncts(right)
            return
    yield expr


def _match_literal(term):
    """Return `(column, pattern)` if `term` is exactly a single-literal grep."""
    children = term.meta.pop()
    if len(children) != 2:
        return None
    right, left = children
    if not (
        left.meta.is_column() and right.meta.is_literal() and right.meta.is_scalar()
    ):
        return None
    name = left.meta.output_name()
    if not name.startswith("sequence_"):
        return None
    # Separately constructed Python UDFs compare unequal with meta.eq.
    # Compare their complete serialization, never deserialize arbitrary UDFs.
    try:
        candidate = _literal(left, right)
        # Pushed UDFs include their resolved output field in Polars 2.2.
        pl.LazyFrame(schema={name: pl.String}).select(candidate).collect_schema()
        if term.meta.serialize() != candidate.meta.serialize():
            return None
    except (TypeError, ValueError, pl.exceptions.PolarsError):
        return None
    pattern = pl.select(right).item()
    if not isinstance(pattern, str) or not pattern:
        return None
    return name, pattern


def _push_literals(predicate):
    """Split AND terms into literal greps for Rust and a residual for Polars.

    The scan decodes every predicate root, so any other elementwise term can
    run on the records that survive the literals.
    """
    patterns = []
    residual = None
    for term in _conjuncts(predicate):
        if hit := _match_literal(term):
            patterns.append(hit)
        else:
            residual = term if residual is None else residual & term
    return patterns, residual


def _buffers(series):
    columns = []
    rows = len(series[0])
    for column in series:
        if column.dtype not in (pl.String, pl.Binary):
            raise TypeError("Matching expects String or Binary columns")
        array = column.fill_null("" if column.dtype == pl.String else b"").to_arrow()
        # Slices can refer to much larger parent buffers. Rebase their offsets.
        if array.offset or len(array.buffers()[1]) != (rows + 1) * 8:
            array = pa.concat_arrays([array])
        _, offsets, data = array.buffers()
        columns.append((bytes(offsets), bytes(data)))
    return columns


def _evaluate(series, *, spec, match_any):
    rows = len(series[0])
    columns = _buffers(series)
    bitmap = _compile(*spec).evaluate(columns, rows, match_any)
    return pl.Series(
        pa.Array.from_buffers(pa.bool_(), rows, [None, pa.py_buffer(bitmap)])
    )


def grep(
    sequence: str | pl.Expr | Sequence[str | pl.Expr],
    patterns: str | Sequence[str],
    *,
    how: Literal["all", "any"] = "all",
    mode: Literal["auto", "fixed", "regex", "fuzzy"] = "auto",
    max_edits: int | None = None,
    inexact: bool = False,
    max_n_frac: float | None = None,
    rc: bool = False,
) -> pl.Expr:
    """Match a set of patterns in one or more columns.

    Each pattern can hit a different target. A match cannot cross targets,
    and null or empty targets are skipped. Results indicate presence only,
    without positions or counts. Up to 32 compiled pattern sets are cached.

    Args:
        sequence: Target column names or expressions, String or Binary.
        patterns: One or more patterns.
        how: `"all"` requires every pattern in the row, `"any"` one or more.
        mode: `"auto"` picks `"fuzzy"` when `max_edits` is set, `"fixed"`
            for uppercase ACGT patterns, and `"regex"` (Rust
            byte regex) otherwise.
        max_edits: Edit budget for fuzzy IUPAC matching with Sassy. Defaults
            to 1 in fuzzy mode. Fuzzy patterns must have equal lengths of
            1–64 bases with fewer edits than bases.
        inexact: In fuzzy mode, skip zero-cost hits.
        max_n_frac: In fuzzy mode, Sassy's `max_n_frac` threshold from 0
            to 1. Defaults to edits divided by pattern length.
        rc: Reverse complement uppercase ACGT literal patterns first.

    Returns:
        A Boolean expression with one value per row.

    Raises:
        ValueError: Invalid patterns or incompatible options.
        TypeError: A pattern is not a string.

    Example:
        >>> r1 = grep("sequence_1", "CGGTATTG", max_edits=1)
        >>> prefix = grep(pl.col("sequence_1").str.slice(0, 12), "^CGG[TA]")
        >>> either = grep(["sequence_1", "sequence_2"], ["CGGT", "ACGC"], how="any")
    """
    targets = [sequence] if isinstance(sequence, (str, pl.Expr)) else list(sequence)
    pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
    if not targets or how not in ("any", "all"):
        raise ValueError("Provide a target and set how to 'any' or 'all'")
    if not all(isinstance(p, str) for p in pats):
        raise TypeError("Patterns must be strings")
    if mode not in ("auto", "fixed", "regex", "fuzzy"):
        raise ValueError("Unknown grep mode")
    dna = all(set(p) <= set("ACGT") for p in pats)
    if mode == "auto":
        mode = "fuzzy" if max_edits is not None else "fixed" if dna else "regex"
    if mode != "fuzzy" and (max_edits is not None or inexact or max_n_frac is not None):
        raise ValueError("Edit distance options require fuzzy matching")
    if rc:
        if not dna or mode == "regex":
            raise ValueError("rc requires literal uppercase ACGT patterns")
        complement = str.maketrans("ACGT", "TGCA")
        pats = tuple(p.translate(complement)[::-1] for p in pats)
    if max_edits is not None and max_edits < 0:
        raise ValueError("max_edits must be nonnegative")
    if max_edits is None:
        max_edits = 1 if mode == "fuzzy" else 0
    spec = (pats, mode, max_edits, inexact, max_n_frac)
    _compile(*spec)  # Validate before scanning. Keep the expression serializable.
    if mode == "fixed" and len(pats) == len(targets) == 1:
        return _literal(targets[0], pl.lit(pats[0]))
    return pl.map_batches(
        targets,
        partial(_evaluate, spec=spec, match_any=how == "any"),
        return_dtype=pl.Boolean,
        is_elementwise=True,
    )


_Targets = str | pl.Expr | Sequence[str | pl.Expr]
_Strings = str | Sequence[str] | pl.Series


def _exact_targets(sequence, patterns):
    targets = [sequence] if isinstance(sequence, (str, pl.Expr)) else list(sequence)
    if not targets:
        raise ValueError("Provide at least one target")
    pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
    if not all(isinstance(p, str) for p in pats):
        raise TypeError("Patterns must be strings")
    return targets, (pats, "count", 0, False, None)


class _MatchIds:
    def __init__(self, spec):
        self.spec = spec
        # Avoid hashing a large pattern tuple for every streaming batch.
        self.matcher = _compile(*spec)

    def __reduce__(self):
        return type(self), (self.spec,)

    def __call__(self, series):
        rows = len(series[0])
        offsets, data = self.matcher.match_ids(_buffers(series), rows)
        ids = pa.Array.from_buffers(
            pa.uint32(), len(data) // 4, [None, pa.py_buffer(data)]
        )
        return pl.Series(
            pa.Array.from_buffers(
                pa.large_list(pa.uint32()),
                rows,
                [None, pa.py_buffer(offsets)],
                children=[ids],
            )
        )


def match_patterns(sequence: _Targets, patterns: _Strings) -> pl.Expr:
    """Return the zero-based IDs of exact literal matches in each record.

    IDs are positions in the supplied pattern list, in ascending order.
    Each ID appears once per row even for repeated hits across targets.
    Overlapping matches and duplicate library entries keep distinct IDs.
    Null targets are skipped. A row with no matches yields an empty list.

    Args:
        sequence: One or more String or Binary columns or expressions.
        patterns: Nonempty case-sensitive literal strings, in library order.

    Returns:
        A List(UInt32) expression named `pattern_id`. Use
        `explode("pattern_id", empty_as_null=False)` to keep only hits.

    Example:
        >>> df = pl.DataFrame({"seq": ["AAAA", "AC", None]})
        >>> df.select(match_patterns("seq", ["AA", "A", "AA"])).to_series().to_list()
        [[0, 1, 2], [1], []]
    """
    targets, spec = _exact_targets(sequence, patterns)
    return pl.map_batches(
        targets, _MatchIds(spec), return_dtype=pl.List(pl.UInt32), is_elementwise=True
    ).alias("pattern_id")


def _library(sequence, patterns, names):
    targets, spec = _exact_targets(sequence, patterns)
    pats = spec[0]
    labels = {}
    if names is not None:
        ids = [names] if isinstance(names, str) else list(names)
        if len(ids) != len(pats):
            raise ValueError("Provide one name per pattern")
        if not all(isinstance(n, str) for n in ids):
            raise TypeError("Names must be strings")
        labels["name"] = ids
    _compile(*spec)
    return targets, spec, pl.DataFrame({**labels, "pattern": pats})


def _counts(series, *, spec):
    values = _compile(*spec).count_records(_buffers(series), len(series[0]))
    return pl.Series("count", values, dtype=pl.UInt64)


def count_patterns(
    sequence: _Targets, patterns: _Strings, *, names: _Strings | None = None
) -> list[pl.Expr]:
    """Build a Polars selection with one row per case-sensitive literal.

    Pass the result directly to `select`. Each input row contributes at most
    once per pattern across all targets. Matches can overlap but cannot span
    columns. Null targets are skipped. Duplicate patterns and zero counts
    are retained in input order.

    Args:
        sequence: One or more String or Binary columns or expressions.
        patterns: Nonempty literal strings, including a Polars Series.
        names: Optional string labels aligned with the patterns.

    Returns:
        Expressions for optional `name`, `pattern` and UInt64 `count`.
        Polars may materialize the target columns for this aggregation.
        Use `count_patterns_streaming` for large scans.

    Example:
        >>> df = pl.DataFrame({"seq": ["AAA", "AC"]})
        >>> df.select(count_patterns("seq", ["AA", "A", "G"])).rows()
        [('AA', 1), ('A', 2), ('G', 0)]
    """
    targets, spec, library = _library(sequence, patterns, names)
    counts = pl.map_batches(
        targets, partial(_counts, spec=spec), return_dtype=pl.UInt64
    )
    return [*(pl.lit(s) for s in library.get_columns()), counts.alias("count")]


def count_patterns_streaming(
    reads: pl.LazyFrame | str | Path,
    sequence: _Targets,
    patterns: _Strings,
    *,
    names: _Strings | None = None,
    batch_size: int = 262144,
) -> pl.DataFrame:
    """Count records in a CBQ file or LazyFrame, returning a `count_patterns` table.

    With a CBQ path and sequence column names, Rust counts directly from
    memory-mapped blocks in parallel. Keep the file unchanged during the scan.
    Expressions, other columns and LazyFrames use Polars batches. Each worker
    keeps counters proportional to the library size. Upstream operations
    such as sorting may require additional memory.

    Args:
        reads: Local CBQ path or LazyFrame to consume, such as a filtered `scan_cbq`.
        sequence: One or more String or Binary columns or expressions.
        patterns: Nonempty case-sensitive literal strings.
        names: Optional string labels aligned with the patterns.
        batch_size: Requested rows per Polars batch. Native scans use CBQ blocks.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    targets, spec, library = _library(sequence, patterns, names)
    if isinstance(reads, (str, Path)):
        from . import scan_cbq

        if all(isinstance(t, str) and t.startswith("sequence_") for t in targets):
            values = _compile(*spec).count_cbq(reads, targets)
            if values is not None:
                return library.with_columns(pl.Series("count", values, dtype=pl.UInt64))
        reads = scan_cbq(reads)
    projected = reads.select(
        (pl.col(t) if isinstance(t, str) else t).alias(str(i))
        for i, t in enumerate(targets)
    )
    counts = pl.Series("count", [0] * library.height, dtype=pl.UInt64)
    for batch in projected.collect_batches(chunk_size=batch_size, engine="streaming"):
        counts = counts + _counts(batch.get_columns(), spec=spec)
    return library.with_columns(counts)
