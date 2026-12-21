from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import binseq as bq

DATA = Path(__file__).parent / "data"
V1 = DATA / "subset.cbq"


@pytest.mark.parametrize("path", [V1, DATA / "launch-v2.cbq"])
def test_fetch(path):
    frame = bq.read_cbq(path)
    ids = [frame.height - 1, 0, frame.height // 2, 0, frame.height - 1]
    assert_frame_equal(bq.fetch_cbq(path, iter(ids)), frame[ids])
    names = ["sequence_1", "tags_other", "length_1"]
    assert_frame_equal(
        bq.fetch_cbq(path, pl.Series(ids, dtype=pl.UInt64), columns=names),
        frame[ids].select(names),
    )
    assert_frame_equal(bq.fetch_cbq(path, []), frame.head(0))
    assert bq.fetch_cbq(path, ids, columns=[]).shape == (len(ids), 0)


def test_empty_file(tmp_path):
    path = tmp_path / "empty.cbq"
    bq.write_cbq(pl.DataFrame(schema={"sequence_1": pl.String}), path)
    assert_frame_equal(bq.fetch_cbq(path, []), bq.read_cbq(path))
    with pytest.raises(IndexError):
        bq.fetch_cbq(path, [0])


@pytest.mark.parametrize("bad", [-1, 24893, 2**64 - 1, 2**64])
def test_bounds(bad):
    with pytest.raises(IndexError, match="record_id"):
        bq.fetch_cbq(V1, [0, bad])


@pytest.mark.parametrize("bad", [True, None, "2", 1.5])
def test_types(bad):
    with pytest.raises(TypeError):
        bq.fetch_cbq(V1, [bad])


def test_columns():
    with pytest.raises(ValueError, match="Unknown"):
        bq.fetch_cbq(V1, [], columns=["typo"])
    with pytest.raises(ValueError, match="Duplicate"):
        bq.fetch_cbq(V1, [0], columns=["tags", "tags"])
    with pytest.raises(TypeError):
        bq.fetch_cbq(V1, [0], columns="tags")


def test_skip_unrequested_blocks_and_columns(tmp_path):
    source = DATA / "launch-v2.cbq"
    data = bytearray(source.read_bytes())
    # Corrupt only the sequence payload in the first block.
    first = data.index(b"BLK\x02")
    directory_end = first + 40 + data[first + 4] * 32
    lengths = int.from_bytes(data[first + 48 : first + 56], "little")
    data[directory_end + lengths] ^= 1
    path = tmp_path / "damaged.cbq"
    path.write_bytes(data)
    frame = bq.read_cbq(source)
    assert_frame_equal(bq.fetch_cbq(path, [frame.height - 1]), frame.tail(1))
    assert_frame_equal(
        bq.fetch_cbq(path, [0], columns=["length_1"]), frame.head(1).select("length_1")
    )
    with pytest.raises(OSError, match="checksum"):
        bq.fetch_cbq(path, [0])
