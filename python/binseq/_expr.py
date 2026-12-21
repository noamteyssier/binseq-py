"""Row-local sequence operations shared by Polars and CBQ projections."""

import re
from dataclasses import dataclass
from functools import partial

import polars as pl
import pyarrow as pa

from ._grep import _buffers
from ._native import build_tags as _build_tags
from ._native import reverse_complement as _reverse_complement


def gc_fraction(sequence: str | pl.Expr) -> pl.Expr:
    """Fraction of bases that are G or C, ignoring case.

    Ambiguous bases count in the denominator. The denominator is the byte
    length, which equals the base count for ASCII sequences.

    Args:
        sequence: A column name or a String expression.

    Returns:
        A Float64 expression, null for empty or null sequences.

    Example:
        >>> import polars as pl
        >>> pl.DataFrame({"s": ["GCAT", ""]}).select(gc_fraction("s"))["s"].to_list()
        [0.5, None]
    """
    seq = pl.col(sequence) if isinstance(sequence, str) else sequence
    length = seq.str.len_bytes()
    return seq.str.count_matches("[GCgc]") / pl.when(length > 0).then(length)


def _revcomp(column: pl.Series) -> pl.Series:
    if column.dtype != pl.String:
        raise TypeError("revcomp expects a String column")
    array = column.to_arrow()
    if array.offset:
        array = pa.concat_arrays([array])
    validity, offsets, data = array.buffers()
    out = _reverse_complement(bytes(offsets), bytes(data or b""))
    return pl.Series(
        column.name,
        pa.Array.from_buffers(
            array.type, len(array), [validity, offsets, pa.py_buffer(out)]
        ),
    )


def revcomp(sequence: str | pl.Expr) -> pl.Expr:
    """Reverse complement each sequence.

    IUPAC codes swap with their complements (R/Y, K/M, B/V, D/H) and case is
    preserved. N, S, W and other characters, including U, stay unchanged.
    Nulls stay null.

    Args:
        sequence: A column name or a String expression of ASCII sequences.

    Returns:
        A String expression with the input's name.

    Raises:
        ValueError: A sequence is not ASCII.

    Example:
        >>> import polars as pl
        >>> df = pl.DataFrame({"s": ["ACGTN", "acgR", None]})
        >>> df.select(revcomp("s"))["s"].to_list()
        ['NACGT', 'Ycgt', None]
    """
    seq = pl.col(sequence) if isinstance(sequence, str) else sequence
    return seq.map_batches(_revcomp, return_dtype=pl.String, is_elementwise=True)


def _integer(name: str, value: int, low: int = 0, high: int = 2**32 - 1) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")


@dataclass(frozen=True, slots=True)
class Segment:
    """A window on one sequence column, created by `segment`.

    Attributes:
        number: One-based segment number, referring to `sequence_N`.
        offset: Zero-based start of the window, in characters.
        length: Maximum window length, or `None` for the rest of the read.
    """

    number: int
    offset: int = 0
    length: int | None = None

    def __post_init__(self):
        _integer("segment", self.number, 1, 255)
        _integer("offset", self.offset)
        if self.length is not None:
            _integer("length", self.length)

    def slice(self, offset: int, length: int | None = None) -> "Segment":
        """Narrow the window, relative to the current view.

        A short read gives a shorter window, possibly empty.

        Args:
            offset: Zero-based start within the current window.
            length: Maximum characters to keep. Defaults to the rest.

        Returns:
            A new, narrower `Segment`.

        Example:
            >>> segment(1).slice(8, 32).slice(4)
            Segment(number=1, offset=12, length=28)
        """
        _integer("offset", offset)
        if length is not None:
            _integer("length", length)
        if self.length is not None:
            offset = min(offset, self.length)
            remaining = self.length - offset
            length = remaining if length is None else min(length, remaining)
        return Segment(self.number, self.offset + offset, length)

    def gc_fraction(self) -> "Feature":
        """GC fraction of the window, as in `binseq.gc_fraction`.

        Returns:
            A Float64 `Feature`, null for null or empty windows.
        """
        return Feature(self)

    def contains(self, literal: str) -> "Feature":
        """Test whether the window contains a literal, case-sensitively.

        Args:
            literal: Nonempty text to search for.

        Returns:
            A Boolean `Feature`. Empty windows give false and null input
            gives null.
        """
        if not isinstance(literal, str):
            raise TypeError("literal must be a string")
        if not literal:
            raise ValueError("literal must be nonempty")
        return Feature(self, literal)


@dataclass(frozen=True, slots=True)
class Feature:
    """A GC fraction or a literal search on a `Segment` window.

    Combine features with `binseq.expr`, or pass them to
    `binseq.scan_features` to compute them during the CBQ scan.

    Attributes:
        view: The window the feature reads.
        literal: The search text, or `None` for GC fraction.
    """

    view: Segment
    literal: str | None = None

    def to_polars(self) -> pl.Expr:
        """Convert this feature to a standalone Polars expression.

        Returns:
            An expression named `gc_fraction` or `contains`.
        """
        seq = pl.col(f"sequence_{self.view.number}")
        if self.view.offset or self.view.length is not None:
            seq = seq.str.slice(self.view.offset, self.view.length)
        if self.literal is None:
            return gc_fraction(seq).alias("gc_fraction")
        return seq.str.contains(self.literal, literal=True).alias("contains")


def segment(number: int) -> Segment:
    """Refer to the `sequence_N` column by its one-based segment number.

    Args:
        number: Segment number from 1 to 255. Use 1 and 2 for paired reads.

    Returns:
        A `Segment` covering the whole sequence.
    """
    return Segment(number)


def expr(**features: Feature) -> pl.Expr:
    """Combine named features into one Polars Struct expression.

    The expression works on any frame with `sequence_N` columns, including
    `scan_cbq` results, DataFrames and Parquet scans.

    Args:
        **features: Output field names mapped to features, in field order.

    Returns:
        A Struct expression with one value per input row.

    Raises:
        ValueError: No features were given.

    Example:
        >>> window = segment(1).slice(8, 32)
        >>> features = expr(gc=window.gc_fraction(), hit=window.contains("ACGT"))
    """
    if not features:
        raise ValueError("provide at least one named feature")
    fields = []
    for name, feature in features.items():
        if not isinstance(feature, Feature):
            raise TypeError(f"{name} must be a segment feature")
        fields.append(feature.to_polars().alias(name))
    return pl.struct(fields)


_TAG_KEY = re.compile(r"[A-Za-z][A-Za-z0-9]")


def _fixed(column: pl.Series) -> bytes:
    array = column.to_arrow()
    if array.offset:
        array = pa.concat_arrays([array])
    return bytes(array.buffers()[1])


def _tag_field(key: str, column: pl.Series):
    valid = _fixed(column.is_not_null().cast(pl.UInt8))
    if column.dtype == pl.String:
        return key, ord("Z"), valid, *_buffers([column])[0]
    if column.dtype.is_integer():
        return key, ord("i"), valid, b"", _fixed(column.cast(pl.Int64).fill_null(0))
    if column.dtype.is_float():
        return key, ord("f"), valid, b"", _fixed(column.cast(pl.Float32).fill_null(0))
    raise TypeError(f"tag {key} must be a String, integer or float column")


def _tags(batch: pl.Series, *, base: bool) -> pl.Series:
    columns = batch.struct.unnest().get_columns()
    if base:
        if columns[0].dtype != pl.Binary:
            raise TypeError("base tags must be a Binary column")
        base_buffers, columns = _buffers(columns[:1])[0], columns[1:]
    else:
        base_buffers = None
    fields = [_tag_field(c.name, c) for c in columns]
    offsets, data = _build_tags(len(batch), base_buffers, fields)
    array = pa.Array.from_buffers(
        pa.large_binary(), len(batch), [None, pa.py_buffer(offsets), pa.py_buffer(data)]
    )
    return pl.Series("tags", array)


def tags(base: str | pl.Expr | None = None, **fields: str | pl.Expr) -> pl.Expr:
    """Build SAM/BAM auxiliary tags for the `tags` column of `write_cbq`.

    The tag type follows each field's dtype: String gives `Z`, integers give
    the smallest BAM integer type that holds the value (as htslib writes them),
    and floats give `f`. A null value leaves that tag out of the row. Tags
    appear in argument order, after any `base` tags.

    Args:
        base: Existing Binary tags to keep, such as the `tags` column of
            `scan_cbq`. Null counts as no tags.
        **fields: Two-character tag keys mapped to column names or
            expressions. Use `pl.lit` for a constant.

    Returns:
        A Binary expression named `tags`.

    Raises:
        ValueError: A key is invalid, a `base` row already has the key, a
            string contains NUL or an integer is outside the BAM range.
        TypeError: A field is not a String, integer or float column.

    Example:
        >>> import polars as pl
        >>> df = pl.DataFrame({"bc": ["ACGT", None], "id": [3, 300]})
        >>> df.select(tags(CB="bc", BI="id"))["tags"].to_list()
        [b'CBZACGT\\x00BIC\\x03', b'BIS,\\x01']
    """
    for key in fields:
        if not _TAG_KEY.fullmatch(key):
            raise ValueError(f"invalid tag key {key!r}")
    if base is None and not fields:
        raise ValueError("provide base tags or at least one tag field")
    exprs = [pl.col(e) if isinstance(e, str) else e for e in fields.values()]
    exprs = [e.alias(k) for k, e in zip(fields, exprs)]
    if base is not None:
        exprs.insert(
            0, (pl.col(base) if isinstance(base, str) else base).alias("_base")
        )
    return (
        pl.struct(exprs)
        .map_batches(
            partial(_tags, base=base is not None),
            return_dtype=pl.Binary,
            is_elementwise=True,
        )
        .alias("tags")
    )
