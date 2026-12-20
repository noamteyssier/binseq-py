from collections.abc import Sequence
from functools import lru_cache, partial
from typing import Literal

import polars as pl
import pyarrow as pa

from ._native import BaseComposition as _BaseComposition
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


def _strings(values: _Strings) -> tuple[str, ...]:
    return (values,) if isinstance(values, str) else tuple(values)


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


def match_patterns(
    sequence: _Targets, patterns: _Strings, *, max_mismatches: int = 0
) -> pl.Expr:
    """Return the zero-based IDs of literal matches in each record.

    IDs are positions in the supplied pattern list, in ascending order.
    Each ID appears once per row even for repeated hits across targets.
    Overlapping matches and duplicate library entries keep distinct IDs.
    Null targets are skipped. A row with no matches yields an empty list.

    With `max_mismatches=1`, every window of each target is looked up in a
    seqhash index of the patterns and their one-substitution variants
    (A, C, G, T or N). Windows within one substitution of two patterns are
    ambiguous and dropped. Searching whole reads against a large library
    finds chance hits, so slice the target to the expected window.

    Args:
        sequence: One or more String or Binary columns or expressions.
        patterns: Nonempty case-sensitive literal strings, in library order.
            With `max_mismatches=1` they must be uppercase ACGTN of one
            length.
        max_mismatches: 0 for exact matching (Aho-Corasick) or 1 for at
            most one substitution (seqhash).

    Returns:
        A List(UInt32) expression named `pattern_id`. Use
        `explode("pattern_id", empty_as_null=False)` to keep only hits.

    Example:
        >>> df = pl.DataFrame({"seq": ["AAAA", "AC", None]})
        >>> df.select(match_patterns("seq", ["AA", "A", "AA"])).to_series().to_list()
        [[0, 1, 2], [1], []]
        >>> df.select(match_patterns("seq", ["AC", "GG"], max_mismatches=1)).to_series().to_list()
        [[0], [0], []]
    """
    targets = [sequence] if isinstance(sequence, (str, pl.Expr)) else list(sequence)
    if not targets:
        raise ValueError("Provide at least one target")
    pats = _strings(patterns)
    if not all(isinstance(p, str) for p in pats):
        raise TypeError("Patterns must be strings")
    if max_mismatches not in (0, 1):
        raise ValueError("max_mismatches must be 0 or 1")
    spec = (pats, "mismatch" if max_mismatches else "ids", 0, False, None)
    return pl.map_batches(
        targets, _MatchIds(spec), return_dtype=pl.List(pl.UInt32), is_elementwise=True
    ).alias("pattern_id")


def count_patterns(
    reads: pl.LazyFrame,
    sequence: _Targets,
    patterns: _Strings,
    *,
    names: _Strings | None = None,
    max_mismatches: int = 0,
) -> pl.LazyFrame:
    """Count matching records per literal in a lazy Polars query.

    Use directly or with `LazyFrame.pipe`. Each record contributes at most
    once per pattern across all targets, following `match_patterns` semantics.
    Duplicate and unmatched library entries are retained in input order.

    Args:
        reads: Input LazyFrame, optionally filtered or transformed.
        sequence: One or more String or Binary columns or expressions.
        patterns: Nonempty case-sensitive literal strings in library order.
        names: Optional string labels aligned with the patterns.
        max_mismatches: Passed to `match_patterns`.

    Returns:
        A LazyFrame with optional `name`, `pattern` and UInt64 `count` columns.

    Example:
        >>> reads = pl.LazyFrame({"seq": ["AAA", "AC"]})
        >>> query = reads.pipe(count_patterns, "seq", ["AA", "A", "G"])
        >>> query.collect(engine="streaming").rows()
        [('AA', 1), ('A', 2), ('G', 0)]
    """
    pats = _strings(patterns)
    matches = match_patterns(sequence, pats, max_mismatches=max_mismatches)
    labels = {}
    if names is not None:
        ids = _strings(names)
        if len(ids) != len(pats):
            raise ValueError("Provide one name per pattern")
        if not all(isinstance(n, str) for n in ids):
            raise TypeError("Names must be strings")
        labels["name"] = ids

    library = pl.LazyFrame({**labels, "pattern": pats}).with_row_index("pattern_id")
    # Sum UInt64 weights so counts are independent of the Polars index width.
    counts = (
        reads.select(matches)
        .explode("pattern_id", empty_as_null=False)
        .with_columns(pl.lit(1, dtype=pl.UInt64).alias("count"))
        .group_by("pattern_id")
        .agg(pl.col("count").sum())
    )
    return library.join(
        counts, on="pattern_id", how="left", maintain_order="left"
    ).select(*labels, "pattern", pl.col("count").fill_null(0))


def base_composition(
    reads: pl.LazyFrame, sequence: str | pl.Expr = "sequence_1"
) -> pl.DataFrame:
    """Count A, C, G, T and N at each sequence position.

    Use directly or with `LazyFrame.pipe`. The query is streamed in batches,
    so filters, slices and `head` apply before counting. Bases are
    case-insensitive. Ambiguity codes and other characters count as N.
    Positions extend to the longest sequence. Null sequences are skipped.

    Args:
        reads: Input LazyFrame, optionally filtered or transformed.
        sequence: A String column name or expression, such as a window.

    Returns:
        A DataFrame with UInt32 `position` and UInt64 `A`, `C`, `G`, `T`
        and `N` columns, one row per position.

    Example:
        >>> reads = pl.LazyFrame({"seq": ["ACN", "aR", None]})
        >>> reads.pipe(base_composition, "seq").rows()
        [(0, 2, 0, 0, 0, 0), (1, 0, 1, 0, 0, 1), (2, 0, 0, 0, 0, 1)]
    """
    seq = pl.col(sequence) if isinstance(sequence, str) else sequence
    counts = _BaseComposition()
    for batch in reads.select(seq).collect_batches(engine="streaming"):
        ((offsets, data),) = _buffers([batch.to_series()])
        counts.push(offsets, data)
    return pl.DataFrame(
        counts.counts(), schema={base: pl.UInt64 for base in "ACGTN"}, orient="row"
    ).with_row_index("position")
