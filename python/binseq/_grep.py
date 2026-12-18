from collections.abc import Sequence
from functools import lru_cache, partial
from operator import eq, ge, gt, le, lt, ne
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
    raise TypeError("grep expects String or Binary columns")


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


def _push_literals(predicate):
    """Recognize exact grep expressions without parsing Polars' wire format."""
    patterns = []
    residual = None
    for term in _conjuncts(predicate):
        children = term.meta.pop()
        if len(children) != 2:
            return [], predicate
        right, left = children
        if not (
            left.meta.is_column() and right.meta.is_literal() and right.meta.is_scalar()
        ):
            return [], predicate
        name = left.meta.output_name()
        if name == "record_id" and any(
            term.meta.eq(op(left, right)) for op in (lt, le, gt, ge, eq, ne)
        ):
            residual = term if residual is None else residual & term
            continue
        if not name.startswith("sequence_"):
            return [], predicate
        # Separately constructed Python UDFs compare unequal with meta.eq.
        # Compare their complete serialization, never deserialize arbitrary UDFs.
        try:
            candidate = _literal(left, right)
            # Pushed UDFs include their resolved output field in Polars 2.2.
            pl.LazyFrame(schema={name: pl.String}).select(candidate).collect_schema()
            if term.meta.serialize() != candidate.meta.serialize():
                return [], predicate
        except (TypeError, ValueError, pl.exceptions.PolarsError):
            return [], predicate
        pattern = pl.select(right).item()
        if not isinstance(pattern, str) or not pattern:
            return [], predicate
        patterns.append((name, pattern))
    return patterns, residual


def _evaluate(series, *, spec, match_any):
    columns = []
    rows = len(series[0])
    for column in series:
        if column.dtype not in (pl.String, pl.Binary):
            raise TypeError("grep expects String or Binary columns")
        array = column.fill_null("" if column.dtype == pl.String else b"").to_arrow()
        # Slices can refer to much larger parent buffers. Rebase their offsets.
        if array.offset or len(array.buffers()[1]) != (rows + 1) * 8:
            array = pa.concat_arrays([array])
        _, offsets, data = array.buffers()
        columns.append((bytes(offsets), bytes(data)))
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
