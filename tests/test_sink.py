from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import binseq as bq

CBQ = Path(__file__).resolve().parent / "data/subset.cbq"


@pytest.mark.parametrize("size", [0, 16385])
def test_sink_order(tmp_path, size):
    query = (
        bq.scan_cbq(CBQ)
        .filter(pl.col("record_id") % 5 != 0)
        .slice(101, size)
        .select(pl.col("sequence_2").str.slice(1).alias("sequence_1"), "tags_other")
    )
    eager = tmp_path / "eager.cbq"
    streamed = tmp_path / "streamed.cbq"
    bq.write_cbq(query.collect(), eager)
    bq.sink_cbq(query, streamed, metadata={"sample": "subset"})
    assert_frame_equal(bq.read_cbq(eager), bq.read_cbq(streamed))
    assert bq.inspect_cbq(streamed).metadata == {"sample": "subset"}
    assert bq.inspect_cbq(streamed).num_records == size


def test_filtered_copy(tmp_path):
    path = tmp_path / "hits.cbq"
    query = bq.scan_cbq(CBQ).filter(bq.grep("sequence_1", "CGGTATTG", max_edits=1))
    bq.sink_cbq(query, path)
    assert_frame_equal(
        bq.read_cbq(path).drop("record_id"), query.collect().drop("record_id")
    )


@pytest.mark.parametrize("error", [KeyboardInterrupt, ValueError])
def test_interrupted(tmp_path, monkeypatch, error):
    frame = pl.DataFrame({"sequence_1": ["A"]})

    def batches(self, **kwargs):
        yield frame
        if error is KeyboardInterrupt:
            raise KeyboardInterrupt
        yield frame.rename({"sequence_1": "unexpected"})

    monkeypatch.setattr(pl.LazyFrame, "collect_batches", batches)
    path = tmp_path / "keep.cbq"
    path.write_bytes(b"old")
    with pytest.raises(error):
        bq.sink_cbq(frame.lazy(), path, overwrite=True)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def test_late_error(tmp_path):
    query = pl.DataFrame({"sequence_1": ["AC"] * 9000 + [None]}).lazy()
    with pytest.raises(ValueError, match="sequence_1.*row 9000"):
        bq.sink_cbq(query, tmp_path / "error.cbq")
    assert not list(tmp_path.iterdir())
