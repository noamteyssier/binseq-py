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
@pytest.mark.parametrize(
    "blocks,threads", [(1, 1), (3, 1), (8, 1), (3, 2), (8, 4), (100, 4)]
)
def test_features(engine, blocks, threads):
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
        q = bq.scan_features(
            PAIRED, fields, where=where, batch_blocks=blocks, threads=threads
        )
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
    q = bq.scan_features(PAIRED, fields, where=w.contains("ACGT"), threads=4)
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
        bq.scan_features(SHORT, w.gc_fraction())  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="segment feature"):
        bq.scan_features(SHORT, {"gc": pl.lit(0)})  # ty: ignore[invalid-argument-type]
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


def test_parallel_bounds(monkeypatch):
    import binseq._features as features

    native = features.OrderedScan
    sizes = []

    class Trace:
        def __init__(self, *args):
            self.reader = native(*args)

        def next_batches(self, blocks):
            batch = self.reader.next_batches(blocks)
            if batch is not None:
                sizes.append(len(batch))
            return batch

    monkeypatch.setattr(features, "OrderedScan", Trace)
    w = bq.segment(1).slice(8, 32)
    q = bq.scan_features(PAIRED, {}, where=w.contains("!"), batch_blocks=4, threads=2)
    assert q.collect().height == 0
    assert sizes == [4] * 13 + [3]


@pytest.mark.parametrize("threads", [1, 4])
def test_damaged_data_projection(tmp_path, threads):
    data = bytearray(SHORT.read_bytes())
    # Damage the second block's sequence payload. The first column is SeqLen.
    second = data.index(b"BLK\x02", data.index(b"BLK\x02") + 1)
    directory_end = second + 40 + data[second + 4] * 32
    lengths = int.from_bytes(data[second + 48 : second + 56], "little")
    data[directory_end + lengths] ^= 1
    path = tmp_path / "bad.cbq"
    path.write_bytes(data)
    q = bq.scan_features(path, {"gc": bq.segment(1).gc_fraction()}, threads=threads)
    assert q.select("record_id").collect().height == 6
    assert q.head(1).collect().height == 1
    with pytest.raises(OSError, match="checksum"):
        q.collect()


def test_bad_cumulative_count(tmp_path):
    data = bytearray(PAIRED.read_bytes())
    # V1 has a fixed-size header with no block checksum.
    data[64 + 80] ^= 1
    path = tmp_path / "bad.cbq"
    path.write_bytes(data)
    with pytest.raises(OSError, match="record counts differ"):
        bq.scan_features(path, {}, threads=2).collect()


def test_parallel_input_empty_and_clustered(tmp_path):
    w = bq.segment(1)
    fields = {"gc": w.gc_fraction(), "hit": w.contains("T")}
    path = tmp_path / "clusters.cbq"
    for seqs in [[], ["A" * 100] * 60000 + ["ACGT" * 25] * 60000 + ["C" * 100] * 60000]:
        frame = pl.DataFrame({"sequence_1": seqs}, schema={"sequence_1": pl.String})
        bq.write_cbq(frame, path, overwrite=True)
        where = w.contains("CG")
        q = bq.scan_features(path, fields, where=where, threads=3, batch_blocks=2)
        expected = reference(path, fields, where).collect()
        for _ in range(2):
            assert_frame_equal(
                q.collect(engine="streaming"), expected, check_exact=True
            )


def test_invalid_thread_count():
    with pytest.raises(ValueError, match="threads"):
        bq.scan_features(PAIRED, {}, threads=0)


@pytest.mark.parametrize("threads", [1, 2])
def test_invalid_utf8_sequence_is_value_error(threads):
    # The Python writer only accepts ASCII, so this fixture has raw 0xff bytes.
    q = bq.scan_features(
        DATA / "invalid-utf8.cbq", {"gc": bq.segment(1).gc_fraction()}, threads=threads
    )
    with pytest.raises(ValueError, match="invalid UTF-8 in sequence_1 at record 1"):
        q.collect()


def test_scan_diagnostics(caplog):
    w = bq.segment(1).slice(8, 32)
    q = bq.scan_features(
        PAIRED,
        {"gc": w.gc_fraction(), "same": w.gc_fraction()},
        where=w.contains("ACGT"),
        threads=3,
    )
    assert "batch_blocks=8" in q.explain()
    with caplog.at_level("DEBUG", logger="binseq.features"):
        q.head(1).collect()
    assert "views=1 decode=Seq where=True limit=1" in caplog.text
    assert "rows=1 buffer_bytes=16" in caplog.text
    caplog.clear()
    with caplog.at_level("DEBUG", logger="binseq.features"):
        bq.scan_features(SHORT, {"gc": w.gc_fraction()}).select("record_id").collect()
    assert "views=0 decode=SeqLen" in caplog.text


def test_revcomp():
    df = pl.DataFrame({"s": ["ACGTN", "acgR", None, "", "GGA"]})
    assert df.select(bq.revcomp("s"))["s"].to_list() == [
        "NACGT",
        "Ycgt",
        None,
        "",
        "TCC",
    ]
    # Sliced inputs, composition with other expressions, and a full round trip.
    sliced = df.slice(1, 3).select(bq.revcomp(pl.col("s").str.slice(1)))
    assert sliced["s"].to_list() == ["Ycg", None, ""]
    assert df.select(bq.revcomp(bq.revcomp("s"))).equals(df)
    with pytest.raises(ValueError, match="ASCII"):
        pl.DataFrame({"s": ["Aé"]}).select(bq.revcomp("s"))


def test_revcomp_scan():
    table = str.maketrans("ACGTN", "TGCAN")
    rows = (
        bq.scan_cbq(PAIRED)
        .select("sequence_2", rc=bq.revcomp("sequence_2"))
        .collect(engine="streaming")
    )
    assert all(seq.translate(table)[::-1] == rc for seq, rc in rows.iter_rows())


def test_base_composition():
    reads = bq.scan_cbq(PAIRED)
    seqs = reads.select("sequence_2").collect()["sequence_2"].to_list()
    expected = [[0] * 5 for _ in range(max(map(len, seqs)))]
    for seq in seqs:
        for pos, base in enumerate(seq.upper()):
            expected[pos]["ACGT".find(base) if base in "ACGT" else 4] += 1
    comp = reads.pipe(bq.base_composition, "sequence_2")
    assert comp.drop("position").rows() == [tuple(row) for row in expected]
    assert comp["position"].to_list() == list(range(len(expected)))

    # Filters and windows apply before counting; empty input gives no rows.
    window = pl.col("sequence_1").str.slice(0, 8)
    hits = reads.filter(bq.grep("sequence_1", "^CGG"))
    assert hits.pipe(bq.base_composition, window).height == 8
    empty = pl.LazyFrame({"s": []}, schema={"s": pl.String})
    assert empty.pipe(bq.base_composition, "s").is_empty()
