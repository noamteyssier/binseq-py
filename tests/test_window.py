"""Semantic oracle for the window experiment, independent of the Rust kernels."""

import hashlib
from pathlib import Path
import struct

import polars as pl
from polars.testing import assert_frame_equal
import pytest

import binseq as bq

DATA = Path(__file__).parent / "data"
FEATURES = pl.Struct({"gc": pl.Float64, "hit": pl.Boolean})


def expected(seq, offset=8, length=32, needle="ACGT"):
    if seq is None:
        return {"gc": None, "hit": None}
    window = seq[offset : offset + length]
    size = len(window.encode())
    gc = sum(base in "GCgc" for base in window)
    return {"gc": gc / size if size else None, "hit": needle in window}


def reference(segment=1, offset=8, length=32, needle="ACGT"):
    window = pl.col(f"sequence_{segment}").str.slice(offset, length)
    return pl.struct(
        gc=bq.gc_fraction(window), hit=window.str.contains(needle, literal=True)
    )


def select_hits(reads, features):
    return (
        reads.select("record_id", features.alias("features"))
        .unnest("features")
        .filter(pl.col("hit"))
        .select("record_id", "gc")
    )


@pytest.mark.parametrize(
    "filename,segment,count,digest",
    [
        (
            "subset.cbq",
            1,
            1594,
            "8eec9996fc2555de71ff67c20ab9b16bd0e2b0c76f698ebffa9a6c056ee361c9",
        ),
        (
            "subset.cbq",
            2,
            24172,
            "e328fea8f8043e6e2fae796c76c7881b67d8216f5b397c855ca3cf664885e1ca",
        ),
        (
            "launch-v2.cbq",
            1,
            0,
            hashlib.sha256(b"").hexdigest(),
        ),
    ],
)
def test_window_fixture(filename, segment, count, digest):
    reads = bq.scan_cbq(DATA / filename)
    column = f"sequence_{segment}"
    sequences = reads.select(column).collect()[column]
    oracle = pl.DataFrame(
        {
            "record_id": pl.Series(range(len(sequences)), dtype=pl.UInt64),
            "features": pl.Series([expected(s) for s in sequences], dtype=FEATURES),
        }
    )
    query = reads.select("record_id", reference(segment).alias("features"))
    assert_frame_equal(query.collect(), oracle, check_exact=True)
    hits = select_hits(reads, reference(segment)).collect(engine="streaming")
    assert hits.schema == {"record_id": pl.UInt64, "gc": pl.Float64}
    assert hits.height == count
    packed = b"".join(struct.pack("<Qd", *row) for row in hits.iter_rows())
    assert hashlib.sha256(packed).hexdigest() == digest
