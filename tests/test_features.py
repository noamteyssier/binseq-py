from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal
import pytest

import binseq as bq

DATA = Path(__file__).parent / "data"
PAIRED = DATA / "subset.cbq"
SHORT = DATA / "launch-v2.cbq"


def reference(path, features, where):
    q = bq.scan_cbq(path)
    if where is not None:
        q = q.filter(where.to_polars())
    return q.select("record_id", bq.expr(**features).alias("out")).unnest("out")


@pytest.mark.parametrize("engine", ["auto", "streaming"])
@pytest.mark.parametrize("blocks", [1, 3, 8, 100])
def test_features(engine, blocks):
    w = bq.segment(1).slice(8, 32)
    mate = bq.segment(2)
    fields = {
        "gc": w.gc_fraction(),
        "hit": w.contains("ACGT"),
        "other": mate.slice(3).gc_fraction(),
        "alias": w.gc_fraction(),
        "literal": w.contains("."),
        "whole": bq.segment(1).gc_fraction(),
        "empty": mate.slice(0, 0).gc_fraction(),
    }
    for where in (
        None,
        fields["hit"],
        w.contains("ACGTACGT"),
        mate.contains("A"),
        mate.contains("!"),
    ):
        q = bq.scan_features(PAIRED, fields, where=where, batch_blocks=blocks)
        expected = reference(PAIRED, fields, where).collect(engine=engine)
        assert q.collect_schema() == expected.schema
        assert_frame_equal(q.collect(engine=engine), expected, check_exact=True)
        assert_frame_equal(
            q.select("other", "gc").slice(9, 555).collect(engine=engine),
            expected.select("other", "gc").slice(9, 555),
            check_exact=True,
        )
        assert q.select(pl.len()).collect(engine=engine).item() == expected.height


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_filter_order(engine):
    w = bq.segment(1).slice(8, 32)
    fields = {"gc": w.gc_fraction()}
    where = w.contains("ACGT")
    q = bq.scan_features(PAIRED, fields, where=where)
    expected = reference(PAIRED, fields, where).collect()
    keep = pl.col("gc") > 0.5
    for operation in [
        lambda x: x.head(0),
        lambda x: x.head(100).filter(keep),
        lambda x: x.filter(keep).head(100),
        lambda x: x.select("gc").filter(keep).slice(3, 2),
        lambda x: x.select(pl.col("gc").mean()),
    ]:
        assert_frame_equal(operation(q).collect(engine=engine), operation(expected))


def test_null_bits_and_aliases(tmp_path):
    path = tmp_path / "three.cbq"
    view = bq.segment(3).slice(2, 10).slice(1)
    fields = {
        "gc": view.gc_fraction(),
        "q": view.contains("!"),
        "empty": view.slice(0, 0).gc_fraction(),
    }
    for n in [0, 1, 7, 8, 9, 15, 16, 17]:
        seqs = ["NNNC!G"] * n + ["A", "TTTG", "NNN", "", "C" * 30] * 12
        df = pl.DataFrame(
            {"sequence_1": seqs[::-1], "sequence_2": seqs, "sequence_3": seqs}
        )
        bq.write_cbq(df, path, overwrite=True)
        for where in [None, bq.segment(1).contains("G"), view.contains("!")]:
            actual = bq.scan_features(path, fields, where=where).collect()
            expected = reference(path, fields, where).collect()
            assert_frame_equal(actual, expected, check_exact=True)
    bq.write_cbq(df.clear(), path, overwrite=True)
    assert_frame_equal(
        bq.scan_features(path, fields).collect(),
        reference(path, fields, None).collect(),
    )


def test_ids_only_and_empty_windows():
    w = bq.segment(1).slice(8)
    q = bq.scan_features(
        SHORT, {"gc": w.gc_fraction(), "hit": w.contains("A")}, batch_blocks=1
    )
    assert q.collect().rows() == [(i, None, False) for i in range(6)]
    ids = bq.scan_features(SHORT, {}, where=bq.segment(1).contains("!"))
    assert_frame_equal(ids.collect(), bq.scan_cbq(SHORT).select("record_id").collect())
    assert ids.select(pl.len()).collect().item() == 6


def test_plan_projection_and_limit(monkeypatch):
    import binseq._features as features

    native = features.FeatureScan
    calls = []

    class Trace:
        def __init__(self, path, specs, where, ids):
            calls.append((specs, where, ids))
            self.reader = native(path, specs, where, ids)

        def next_batch(self, blocks, n_rows):
            calls.append((blocks, n_rows))
            return self.reader.next_batch(blocks, n_rows)

    monkeypatch.setattr(features, "FeatureScan", Trace)
    w = bq.segment(1).slice(8, 32)
    fields = {
        "drop": bq.segment(2).contains("AC"),
        "gc": w.gc_fraction(),
        "again": w.gc_fraction(),
    }
    q = bq.scan_features(PAIRED, fields, where=w.contains("ACGT"))
    fields.clear()
    assert not calls
    out = q.select("gc", "again").head(1).collect()
    assert out.rows() == [(0.45, 0.45)]
    assert calls == [([(1, 8, 32, None)], (1, 8, 32, "ACGT"), False), (8, 1)]


def test_truncated_scan_and_early_stop(tmp_path):
    path = tmp_path / "broken.cbq"
    path.write_bytes(PAIRED.read_bytes()[:-16])
    w = bq.segment(1)
    q = bq.scan_features(path, {"gc": w.gc_fraction()}, where=w.contains("A"))
    assert q.head(1).collect().height == 1
    with pytest.raises(OSError, match="truncated|index"):
        q.collect()


def test_invalid_features():
    w = bq.segment(1)
    with pytest.raises(TypeError, match="mapping"):
        bq.scan_features(SHORT, w.gc_fraction())
    with pytest.raises(TypeError, match="segment feature"):
        bq.scan_features(SHORT, {"gc": pl.lit(0)})
    with pytest.raises(TypeError, match="where"):
        bq.scan_features(SHORT, {}, where=w.gc_fraction())
    with pytest.raises(ValueError, match="record_id"):
        bq.scan_features(SHORT, {"record_id": w.gc_fraction()})
    with pytest.raises(ValueError, match="sequence_2"):
        bq.scan_features(SHORT, {}, where=bq.segment(2).contains("G"))
    with pytest.raises(ValueError, match="batch_blocks"):
        bq.scan_features(SHORT, {}, batch_blocks=0)
    with pytest.raises(TypeError, match="batch_blocks"):
        bq.scan_features(SHORT, {}, batch_blocks=True)
