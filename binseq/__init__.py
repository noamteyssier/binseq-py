"""Read and write local CBQ files with Polars."""

from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa
from polars.io.plugins import register_io_source

from ._grep import grep
from ._native import Scan as _Scan
from ._native import inspect as _inspect
from ._write import sink_cbq, write_cbq

__all__ = [
    "write_cbq",
    "sink_cbq",
    "CbqInfo",
    "inspect_cbq",
    "scan_cbq",
    "read_cbq",
    "gc_fraction",
    "grep",
]

_TYPES = {
    "u64": (pl.UInt64, pa.uint64()),
    "u32": (pl.UInt32, pa.uint32()),
    "binary": (pl.Binary, pa.large_binary()),
    # Validate UTF-8 through a strict Polars cast before exposing strings.
    "str": (pl.String, pa.large_binary()),
}


def scan_cbq(path: str | Path) -> pl.LazyFrame:
    """Scan a local CBQ file lazily, keeping all segments of a record on one row."""
    path = Path(path).absolute()
    fields = dict(_Scan(path).schema())
    schema = {name: _TYPES[kind][0] for name, kind in fields.items()}

    def source(with_columns, predicate, n_rows, batch_size):
        # A CBQ block is the natural batch size. Open a fresh cursor per execution.
        reader = _Scan(path)
        names = list(schema) if with_columns is None else with_columns
        reader.project(names)
        while n_rows is None or n_rows > 0:
            batch = reader.next_batch(n_rows)
            if batch is None:
                break
            size, buffers = batch
            if n_rows is not None:
                n_rows -= size
            columns = []
            for name, (offsets, data) in zip(names, buffers, strict=True):
                dtype, arrow_type = _TYPES[fields[name]]
                parts = [None]
                if offsets is not None:
                    parts.append(pa.py_buffer(offsets))
                parts.append(pa.py_buffer(data))
                array = pa.Array.from_buffers(arrow_type, size, parts)
                columns.append(pl.Series(name, array).cast(dtype))
            frame = pl.DataFrame(columns) if columns else pl.DataFrame(height=size)
            yield frame if predicate is None else frame.filter(predicate)

    return register_io_source(
        source, schema=schema, validate_schema=True, explain_name="CBQ"
    )


def read_cbq(path: str | Path) -> pl.DataFrame:
    """Load all records and attributes of a local CBQ file."""
    return scan_cbq(path).collect()


def gc_fraction(sequence: str | pl.Expr) -> pl.Expr:
    """Fraction of all bases that are G or C, ignoring case. Empty reads yield null."""
    seq = pl.col(sequence) if isinstance(sequence, str) else sequence
    length = seq.str.len_bytes()
    return seq.str.count_matches("[GCgc]") / pl.when(length > 0).then(length)


@dataclass(frozen=True)
class CbqInfo:
    """File attributes and counts from the embedded CBQ index."""

    version: int
    num_segments: int
    has_headers: bool
    has_qualities: bool
    has_flags: bool
    num_records: int
    num_blocks: int
    metadata: dict[str, str]


def inspect_cbq(path: str | Path) -> CbqInfo:
    """Read the header, metadata and index without validating record payloads."""
    return CbqInfo(**_inspect(path))
