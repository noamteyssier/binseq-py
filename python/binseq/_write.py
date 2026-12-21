"""Shared schema and Arrow conversion for CBQ writers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

import polars as pl
import pyarrow as pa

from ._native import encode_cbq as _encode_cbq
from ._native import write as _write

_TAG_KEY = "[A-Za-z][A-Za-z0-9]"


@dataclass(frozen=True)
class Layout:
    segments: int
    headers: bool
    qualities: bool
    flags: bool
    tags: bool
    # (key, kind) of each tag_XX column
    tag_fields: tuple[tuple[str, str], ...] = ()


def _tag_kind(name: str, dtype: pl.DataType) -> str:
    # A Null column, such as pl.lit(None), has no values to type.
    if dtype in (pl.String, pl.Null):
        return "str"
    if dtype.is_integer():
        return "i64"
    if dtype in (pl.Float32, pl.Float64):
        return "f32"
    raise TypeError(
        f"{name} must be a String, integer, Float32 or Float64 column, got {dtype}"
    )


def layout(schema: pl.Schema) -> Layout:
    count = sum(name.startswith("sequence_") for name in schema)
    if not 1 <= count <= 255:
        raise ValueError("expected sequence_1 through sequence_N (1–255 segments)")
    if "tags" in schema and "tags_other" in schema:
        raise ValueError("tags and tags_other cannot both be written")
    expected = {
        "flag": pl.UInt64,
        "tags": pl.Binary,
        "tags_other": pl.Binary,
        "record_id": pl.UInt64,
    }
    headers = any(name.startswith("header_") for name in schema)
    qualities = any(name.startswith("quality_") for name in schema)
    for i in range(1, count + 1):
        expected[f"length_{i}"] = pl.UInt32
        required = {f"sequence_{i}": pl.String}
        if headers:
            required[f"header_{i}"] = pl.Binary
        if qualities:
            required[f"quality_{i}"] = pl.Binary
        for name in required:
            if name not in schema:
                raise ValueError(f"missing CBQ column {name}")
        expected.update(required)
    tag_fields = []
    for name, dtype in schema.items():
        if re.fullmatch(f"tag_{_TAG_KEY}", name):
            tag_fields.append((name[4:], _tag_kind(name, dtype)))
            continue
        if name not in expected:
            raise ValueError(f"unknown CBQ column {name}")
        if dtype != expected[name]:
            raise TypeError(f"{name} must be {expected[name]}, got {dtype}")
    return Layout(
        count,
        headers,
        qualities,
        "flag" in schema,
        "tags" in schema or "tags_other" in schema,
        tuple(tag_fields),
    )


def metadata_items(metadata: Mapping[str, str] | None, segments: int):
    if metadata is None:
        return []
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a string mapping")
    items = list(metadata.items())
    for key, value in items:
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("metadata keys and values must be strings")
        if key == "segments":
            labels = [label.strip() for label in value.split(",")]
            if (
                len(labels) != segments
                or len(set(labels)) != segments
                or any(
                    label in ("", ".", "..") or any(c in label for c in "/\\\0")
                    for label in labels
                )
            ):
                raise ValueError(
                    f"segments must contain {segments} unique file-safe labels"
                )
        index = key.removeprefix("segment.")
        if key.startswith("segment.") and index.isdecimal() and int(index) >= segments:
            raise ValueError(f"{key} exceeds the {segments} output segments")
    return items


def _tag_values(column: pl.Series, start: int) -> pl.Series:
    if column.dtype == pl.Null:
        return column.cast(pl.String)
    if column.dtype.is_float():
        values, kind = column.cast(pl.Float32), "float"
        lost = values.is_infinite() & column.is_finite()
    elif column.dtype.is_integer():
        values, kind = column.cast(pl.Int64, strict=False), "integer"
        lost = values.is_null() & column.is_not_null()
    else:
        return column
    if lost.any():
        row = lost.fill_null(False).arg_max() or 0
        raise ValueError(
            f"tags at row {start + row}: {column.name[4:]} value {column[row]} "
            f"does not fit a BAM {kind}"
        )
    return values


def buffers(frame: pl.DataFrame, start: int):
    """Copy only the selected Arrow ranges, including for sliced arrays."""
    columns = {}
    for column in frame:
        name = column.name
        if name.startswith("tag_"):
            column = _tag_values(column, start)
        elif column.null_count():
            row = start + (column.is_null().arg_max() or 0)
            raise ValueError(f"{name} contains null at row {row}")
        if name == "record_id" or name.startswith("length_"):
            continue
        array = column.to_arrow()
        size = (len(array) + 1) * 8
        if column.dtype.is_numeric():
            size = len(array) * array.type.bit_width // 8
        if array.offset or len(array.buffers()[1]) != size:
            array = pa.concat_arrays([array])
        valid, *offsets, data = array.buffers()
        columns["tags" if name == "tags_other" else name] = (
            None if valid is None else bytes(valid),
            bytes(offsets[0]) if offsets else b"",
            bytes(data or b""),
        )
    return columns


def _batches(frames, schema):
    start = 0
    for frame in frames:
        if frame.schema != schema:
            raise ValueError(f"CBQ schema changed at row {start}")
        if frame.height:
            yield frame.height, buffers(frame, start)
            start += frame.height


def write_cbq(
    frame: pl.DataFrame,
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
    overwrite: bool = False,
) -> None:
    """Write a DataFrame to a local CBQ v2 file in row order.

    The frame needs contiguous String columns `sequence_1` to `sequence_N`
    (1–255 segments). Optional Binary `header_N` and `quality_N` groups must
    cover every segment. UInt64 `flag` is optional. `record_id` and
    `length_N` are accepted and regenerated. Other columns are rejected.

    SAM/BAM tags come from `tag_XX` columns, where `XX` is the tag key:
    String is stored as `Z`, integers as the smallest BAM integer type that
    holds the value, and Float32 or Float64 as `f`. Values too large for
    these types are rejected. A null leaves the tag out of that record; no
    other column may contain nulls. An optional Binary `tags_other` or
    `tags` column holds further tags as raw bytes.
    A `tag_XX` column replaces that tag in the raw bytes, also when null.

    Sequences must be ASCII. Case is preserved, including lowercase
    (soft-masked) acgt.
    Each quality must match its sequence length. The file is written to a
    temporary sibling and renamed when complete.

    Args:
        frame: Records to write.
        path: Destination file.
        metadata: String key-value pairs to store. Use
            `{"segments": "R1,R2"}` for bqtools segment labels. After
            filtering a copy, drop stale statistics from the source metadata.
        overwrite: Replace an existing file.

    Raises:
        FileExistsError: `path` exists and `overwrite` is false.
        ValueError: The columns or values do not form valid CBQ records.
        TypeError: A column or metadata value has the wrong type.
    """
    _write_frames(frame.iter_slices(8192), frame.schema, path, metadata, overwrite)


def sink_cbq(
    frame: pl.LazyFrame,
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
    overwrite: bool = False,
) -> None:
    """Stream a LazyFrame into a local CBQ v2 file in order.

    Batches are buffered until each core has about 4 MiB, then compressed
    in parallel and appended in order. Columns, metadata and
    overwrite rules match `write_cbq`. Keep every stored field for a
    lossless copy. Operations like global sorts may still buffer in Polars.

    Args:
        frame: Records to write.
        path: Destination file.
        metadata: String key-value pairs to store.
        overwrite: Replace an existing file.

    Raises:
        FileExistsError: `path` exists and `overwrite` is false.
        ValueError: The columns or values do not form valid CBQ records.
        TypeError: A column or metadata value has the wrong type.
    """
    schema = frame.collect_schema()
    batches = frame.collect_batches(
        chunk_size=8192, maintain_order=True, engine="streaming", lazy=True
    )
    _write_frames(batches, schema, path, metadata, overwrite)


def _write_frames(frames, schema, path, metadata, overwrite):
    fields = layout(schema)
    _write(
        Path(path).absolute(),
        fields,
        metadata_items(metadata, fields.segments),
        overwrite,
        _batches(frames, schema),
    )


def encode_cbq(
    inputs: str | Path | Sequence[str | Path] | Sequence[Sequence[str | Path]],
    path: str | Path,
    *,
    interleaved: int = 1,
    headers: bool = True,
    qualities: bool = True,
    metadata: Mapping[str, str] | None = None,
    threads: int = 0,
    ordered: bool = True,
    overwrite: bool = False,
) -> None:
    """Encode FASTA or FASTQ files into a local CBQ v2 file.

    Pass one file per segment, such as R1 and R2, read in lockstep; they
    must hold the same number of records. A single file with
    `interleaved=2` holds R1 and R2 records alternately. To combine
    several samples or lanes, pass a list of such groups, for example
    `[(a_R1, a_R2), (b_R1, b_R2)]`: they are encoded one after another
    into one file. Inputs may be plain or compressed (gzip, zstd and
    others detected from content) and must be all FASTA or all FASTQ.
    FASTA has no qualities, so none are stored.

    Encoding runs in Rust without Polars, so it is faster than scanning
    FASTQ into a DataFrame and calling `write_cbq`. The file is written
    to a temporary sibling and renamed when complete.

    Args:
        inputs: One FASTX file, one per segment in order, or a list of
            such groups, all the same size.
        path: Destination CBQ file.
        interleaved: Records per sample in each single-file group.
        headers: Store record headers.
        qualities: Store FASTQ quality scores.
        metadata: String key-value pairs to store, as in `write_cbq`.
        threads: Encoding threads; 0 uses `thread_pool_size()`.
        ordered: Keep input order, so `record_id` follows the FASTX
            files. Unordered output is faster and not reproducible.
        overwrite: Replace an existing file.

    Raises:
        FileExistsError: `path` exists and `overwrite` is false.
        ValueError: The inputs or options are invalid.
        TypeError: `inputs` mixes paths and groups of paths.
        OSError: An input cannot be read or parsed, files of one group
            differ in record count, or FASTA and FASTQ are mixed.

    Example:
        >>> import tempfile
        >>> out = Path(tempfile.mkdtemp()) / "subset.cbq"
        >>> pair = ["tests/data/subset_R1.fastq.gz", "tests/data/subset_R2.fastq.gz"]
        >>> encode_cbq(pair, out, metadata={"segments": "R1,R2"})
        >>> inspect_cbq(out).num_records
        24893
        >>> encode_cbq([pair, pair], out, overwrite=True)
        >>> inspect_cbq(out).num_records
        49786
    """
    items = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    files = [Path(i) for i in items if isinstance(i, (str, Path))]
    nested = [[Path(p) for p in i] for i in items if not isinstance(i, (str, Path))]
    if files and nested:
        raise TypeError("inputs mixes paths and groups of paths")
    groups = nested or [files]
    if not groups[0]:
        raise ValueError("encode_cbq needs at least one input")
    width = len(groups[0])
    if any(len(group) != width for group in groups):
        raise ValueError("every input group needs the same number of files")
    if interleaved != 1 and width != 1:
        raise ValueError("interleaved needs one file per group")
    segments = interleaved * width
    if not 1 <= segments <= 255:
        raise ValueError("expected 1–255 segments")
    if threads < 0:
        raise ValueError("threads must be non-negative")
    _encode_cbq(
        groups,
        Path(path).absolute(),
        segments,
        headers,
        qualities,
        metadata_items(metadata, segments),
        threads,
        ordered,
        overwrite,
    )
