"""Row-local sequence operations shared by Polars and CBQ projections."""

from dataclasses import dataclass

import polars as pl


def gc_fraction(sequence: str | pl.Expr) -> pl.Expr:
    """Fraction of all bases that are G or C, ignoring case. Empty reads yield null."""
    seq = pl.col(sequence) if isinstance(sequence, str) else sequence
    length = seq.str.len_bytes()
    return seq.str.count_matches("[GCgc]") / pl.when(length > 0).then(length)


def _integer(name: str, value: int, low: int = 0, high: int = 2**32 - 1) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")


@dataclass(frozen=True, slots=True)
class Segment:
    """A view of a one-based sequence column, sliced in character coordinates."""

    number: int
    offset: int = 0
    length: int | None = None

    def __post_init__(self):
        _integer("segment", self.number, 1, 255)
        _integer("offset", self.offset)
        if self.length is not None:
            _integer("length", self.length)

    def slice(self, offset: int, length: int | None = None) -> "Segment":
        """Take at most length characters from a zero-based, nonnegative offset."""
        _integer("offset", offset)
        if length is not None:
            _integer("length", length)
        if self.length is not None:
            offset = min(offset, self.length)
            remaining = self.length - offset
            length = remaining if length is None else min(length, remaining)
        return Segment(self.number, self.offset + offset, length)

    def gc_fraction(self) -> "Feature":
        """Return a Float64 feature, null for null or empty windows."""
        return Feature(self)

    def contains(self, literal: str) -> "Feature":
        """Search for a case-sensitive literal. Null input gives null."""
        if not isinstance(literal, str):
            raise TypeError("literal must be a string")
        if not literal:
            raise ValueError("literal must be nonempty")
        return Feature(self, literal)


@dataclass(frozen=True, slots=True)
class Feature:
    """A GC fraction or a literal search on a segment view."""

    view: Segment
    literal: str | None = None

    def to_polars(self) -> pl.Expr:
        """Lower a single feature to a Polars expression named gc_fraction or contains."""
        seq = pl.col(f"sequence_{self.view.number}")
        if self.view.offset or self.view.length is not None:
            seq = seq.str.slice(self.view.offset, self.view.length)
        if self.literal is None:
            return gc_fraction(seq).alias("gc_fraction")
        return seq.str.contains(self.literal, literal=True).alias("contains")


def segment(number: int) -> Segment:
    """Refer to sequence_N by its one-based segment number."""
    return Segment(number)


def expr(**features: Feature) -> pl.Expr:
    """Build an ordered Struct expression with one value per input row."""
    if not features:
        raise ValueError("provide at least one named feature")
    fields = []
    for name, feature in features.items():
        if not isinstance(feature, Feature):
            raise TypeError(f"{name} must be a segment feature")
        fields.append(feature.to_polars().alias(name))
    return pl.struct(fields)
