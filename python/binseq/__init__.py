"""Read and write local CBQ files with Polars."""

from collections.abc import Iterable
from dataclasses import dataclass
from operator import index
from pathlib import Path

import polars as pl
import pyarrow as pa
from polars.io.plugins import register_io_source

from ._expr import expr, gc_fraction, segment
from ._features import scan_features
from ._grep import grep
from ._native import Scan as _Scan
from ._native import fetch as _fetch
from ._native import inspect as _inspect
from ._write import sink_cbq, write_cbq

__all__ = [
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
    "grep",
]

_TYPES = {
    "u64": (pl.UInt64, pa.uint64()),
    "u32": (pl.UInt32, pa.uint32()),
    "binary": (pl.Binary, pa.large_binary()),
    # Validate UTF-8 through a strict Polars cast before exposing strings.
    "str": (pl.String, pa.large_binary()),
}


def _frame(schema, size, buffers):
    columns = []
    for (name, kind), (offsets, data) in zip(schema, buffers, strict=True):
        dtype, arrow_type = _TYPES[kind]
        parts = [None]
        if offsets is not None:
            parts.append(pa.py_buffer(offsets))
        parts.append(pa.py_buffer(data))
        array = pa.Array.from_buffers(arrow_type, size, parts)
        columns.append(pl.Series(name, array).cast(dtype))
    return pl.DataFrame(columns) if columns else pl.DataFrame(height=size)


def fetch_cbq(
    path: str | Path,
    record_ids: Iterable[int],
    *,
    columns: Iterable[str] | None = None,
) -> pl.DataFrame:
    """Fetch zero-based record IDs in request order, retaining duplicates.

    IDs refer to this exact file revision. Each selected block is decoded
    once with the requested projection. Invalid IDs raise IndexError.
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
    schema, buffers, size, order = _fetch(Path(path), ids, names)
    if not schema:
        return pl.DataFrame(height=len(ids))
    frame = _frame(schema, size, buffers)
    return frame[order] if order else frame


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
        selected = [(name, fields[name]) for name in names]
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


def read_cbq(path: str | Path) -> pl.DataFrame:
    """Load all records and attributes of a local CBQ file."""
    return scan_cbq(path).collect()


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
