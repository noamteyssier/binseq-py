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


def features_for(segment=1, offset=8, length=32, needle="ACGT"):
    window = bq.segment(segment).slice(offset, length)
    return bq.expr(gc=window.gc_fraction(), hit=window.contains(needle))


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
    query = reads.select("record_id", features_for(segment).alias("features"))
    assert_frame_equal(query.collect(), oracle, check_exact=True)
    hits = select_hits(reads, features_for(segment)).collect(engine="streaming")
    assert hits.schema == {"record_id": pl.UInt64, "gc": pl.Float64}
    assert hits.height == count
    packed = b"".join(struct.pack("<Qd", *row) for row in hits.iter_rows())
    assert hashlib.sha256(packed).hexdigest() == digest


@pytest.mark.parametrize("engine", ["auto", "streaming"])
@pytest.mark.parametrize(
    "offset,length,needle", [(8, 32, "ACGT"), (0, 4, "."), (1, 0, "G"), (3, 9, "é")]
)
def test_boundaries(tmp_path, engine, offset, length, needle):
    seqs = [
        None,
        "",
        "G",
        "gG.C!",
        "ACGTACGT",
        "x" * 8 + "ACGT",
        "x" * 8 + "acgt",
        "a" * 36 + "ACGT",
        "G" * 37 + "ACGT",
        "A" * 7 + "ACGT",
        "xxxxé😀.gcACGT",
        "G" * 8,
        "🎲" * 8 + "ACGT",
        "xx" * 12 + "a" * 32,
        "a\0b",
        None,
    ]
    frame = pl.DataFrame({"sequence_1": ["skip", *seqs, "skip"]}).slice(1, len(seqs))
    oracle = pl.DataFrame(
        {
            "features": pl.Series(
                [expected(s, offset, length, needle) for s in seqs], dtype=FEATURES
            )
        }
    )
    features = features_for(1, offset, length, needle).alias("features")
    file = tmp_path / "window.parquet"
    frame.write_parquet(file, row_group_size=2)
    for source in [frame.lazy(), pl.scan_parquet(file)]:
        assert_frame_equal(
            source.select(features).collect(engine=engine), oracle, check_exact=True
        )
    for size in (1, 2, 5, len(frame)):
        out = pl.concat([batch.select(features) for batch in frame.iter_slices(size)])
        assert_frame_equal(out, oracle, check_exact=True)
        assert_frame_equal(
            out.select("features").head(0), frame.head(0).select(features)
        )


def test_composition():
    q = bq.scan_cbq(DATA / "subset.cbq")
    both = q.select("record_id", features_for().alias("features")).unnest("features")
    for engine in ("auto", "streaming"):
        hits = select_hits(q, reference()).collect(engine=engine)
        filtered = both.filter(pl.col("hit")).drop("hit").collect(engine=engine)
        assert_frame_equal(filtered, hits, check_exact=True)
        summary = both.select(
            pl.col("hit").sum(), pl.col("gc").filter(pl.col("hit")).mean()
        ).collect(engine=engine)
        assert summary.row(0) == pytest.approx((len(hits), hits["gc"].mean()))


def test_nested_slices_and_fields():
    reads = pl.DataFrame({"sequence_2": ["AAGT.A", "", None]})
    view = bq.segment(2).slice(1, 4).slice(1)
    features = bq.expr(
        schema=view.contains("."), gc=view.gc_fraction(), again=view.gc_fraction()
    )
    out = reads.select(features.alias("window")).unnest("window")
    assert out.columns == ["schema", "gc", "again"]
    assert out.rows() == [(True, 1 / 3, 1 / 3), (False, None, None), (None, None, None)]
    empty = view.slice(5, 1).contains("A").to_polars()
    assert reads.select(empty).to_series().to_list() == [False, False, None]
    assert reads.select(view.slice(2, 8).contains("A").to_polars()).item(0, 0) is False


def test_single_feature_keeps_sequence_column():
    reads = pl.DataFrame({"sequence_1": ["ACGT", "GGGG"]})
    hit = bq.segment(1).contains("ACGT").to_polars()
    gc = bq.segment(1).gc_fraction().to_polars()
    out = reads.with_columns(hit, gc)
    assert out.columns == ["sequence_1", "contains", "gc_fraction"]
    assert out["sequence_1"].to_list() == ["ACGT", "GGGG"]
    assert reads.select("sequence_1", gc).columns == ["sequence_1", "gc_fraction"]


def test_invalid_features():
    for n in (0, -1, 256):
        with pytest.raises(ValueError, match="segment"):
            bq.segment(n)
    with pytest.raises(TypeError, match="segment"):
        bq.segment(True)
    view = bq.segment(1)
    for offset, length in [(-1, 1), (0, -1), (2**32, None), (0, 2**32)]:
        with pytest.raises(ValueError, match="offset|length"):
            view.slice(offset, length)
    with pytest.raises(TypeError, match="offset"):
        view.slice(1.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="nonempty"):
        view.contains("")
    with pytest.raises(TypeError, match="literal"):
        view.contains(None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="named feature"):
        bq.expr()
    with pytest.raises(TypeError, match="bad"):
        bq.expr(bad=pl.col("sequence_1"))  # ty: ignore[invalid-argument-type]
