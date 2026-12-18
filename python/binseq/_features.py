"""Explicit feature projection at a CBQ source."""

from collections.abc import Mapping
import logging
from pathlib import Path

import polars as pl
import pyarrow as pa
from polars.io.plugins import register_io_source

from ._expr import Feature, _integer
from ._native import FeatureScan, OrderedScan, Scan


_log = logging.getLogger("binseq.features")


def _spec(feature: Feature):
    view = feature.view
    return view.number, view.offset, view.length, feature.literal


def _array(dtype, size, valid, data):
    mask = None if valid is None else pa.py_buffer(valid)
    return pa.Array.from_buffers(dtype, size, [mask, pa.py_buffer(data)])


def _batches(args, blocks, threads, limit):
    if threads > 1 and blocks > 1 and limit is None:
        reader = OrderedScan(*args, threads)
        while (batches := reader.next_batches(blocks)) is not None:
            yield from batches
        return

    reader = FeatureScan(*args)
    while limit is None or limit > 0:
        batch = reader.next_batch(blocks, limit)
        if batch is None:
            break
        if limit is not None:
            limit -= batch[0]
        yield batch


def scan_features(
    path: str | Path,
    features: Mapping[str, Feature],
    *,
    where: Feature | None = None,
    batch_blocks: int = 8,
    threads: int = 1,
) -> pl.LazyFrame:
    """Compute window features while scanning a CBQ file.

    Only sequences are decoded, and only projected features and the
    predicate are evaluated. Duplicate features share output buffers. Use
    `scan_cbq` when you need other record columns.

    Set the `binseq.features` logger to DEBUG to see the projection and the
    buffer bytes sent to Python per batch.

    Args:
        path: Local CBQ file.
        features: Output column names mapped to features. Pass an empty
            mapping to scan IDs only.
        where: Optional `Segment.contains` predicate. It runs before any
            Polars filters or limits.
        batch_blocks: Maximum CBQ blocks per output batch. A batch also
            ends at the first block boundary after 8,192 rows.
        threads: Decoding threads. Values above 1 memory-map the file and
            decode up to `batch_blocks` blocks in parallel, keeping input
            order. Pushed limits and `batch_blocks=1` use one thread.

    Returns:
        A LazyFrame with UInt64 `record_id` and one column per feature.

    Raises:
        TypeError: A value is not a feature, or `where` is not `contains`.
        ValueError: A name is empty or `record_id`, or a segment is missing.

    Example:
        >>> window = segment(1).slice(8, 32)
        >>> lf = scan_features(
        ...     "tests/data/subset.cbq",
        ...     {"gc": window.gc_fraction()},
        ...     where=window.contains("ACGT"),
        ... )
    """
    _integer("batch_blocks", batch_blocks, 1)
    _integer("threads", threads, 1)
    path = Path(path).absolute()
    fields = dict(Scan(path).schema())
    if not isinstance(features, Mapping):
        raise TypeError("features must be a mapping of names to segment features")
    features = dict(features)
    schema = {"record_id": pl.UInt64}

    def validate(name, feature):
        if not isinstance(feature, Feature):
            raise TypeError(f"{name} must be a segment feature")
        column = f"sequence_{feature.view.number}"
        if column not in fields:
            raise ValueError(f"missing {column} for {name}")

    if where is not None:
        validate("where", where)
        if where.literal is None:
            raise TypeError("where must be a contains predicate")
    for name, feature in features.items():
        if not isinstance(name, str) or not name or name == "record_id":
            raise ValueError(
                "feature names must be nonempty strings other than record_id"
            )
        validate(name, feature)
        schema[name] = pl.Float64 if feature.literal is None else pl.Boolean

    def source(with_columns, predicate, n_rows, batch_size):
        names = list(schema) if with_columns is None else with_columns
        ids = "record_id" in names
        # Deduplicate after projection so redundant aliases share Arrow buffers.
        outputs = list(
            dict.fromkeys(features[name] for name in names if name != "record_id")
        )
        if _log.isEnabledFor(logging.DEBUG):
            views = {f.view for f in outputs}
            if where is not None:
                views.add(where.view)
            _log.debug(
                "CBQ projection columns=%s views=%d decode=%s where=%s limit=%s",
                names,
                len(views),
                "Seq" if views else "SeqLen",
                where is not None,
                n_rows,
            )
        args = (
            path,
            [_spec(f) for f in outputs],
            _spec(where) if where is not None else None,
            ids,
        )
        for size, indices, columns in _batches(args, batch_blocks, threads, n_rows):
            if _log.isEnabledFor(logging.DEBUG):
                exported = len(indices) + sum(
                    len(mask or b"") + len(data) for mask, data in columns
                )
                _log.debug("CBQ output rows=%d buffer_bytes=%d", size, exported)
            if not size:
                continue
            arrays = {}
            for feature, (valid, data) in zip(outputs, columns, strict=True):
                dtype = pa.float64() if feature.literal is None else pa.bool_()
                arrays[feature] = _array(dtype, size, valid, data)
            result = {
                name: _array(pa.uint64(), size, None, indices)
                if name == "record_id"
                else arrays[features[name]]
                for name in names
            }
            frame = pl.DataFrame(result) if result else pl.DataFrame(height=size)
            yield frame if predicate is None else frame.filter(predicate)

    return register_io_source(
        source,
        schema=schema,
        validate_schema=True,
        explain_name="CBQ features",
        explain_detail=f"where={where is not None}, threads={threads}, batch_blocks={batch_blocks}",
    )
