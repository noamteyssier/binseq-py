import os
from pathlib import Path
import subprocess
import sys

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import binseq as bq

DATA = Path(__file__).resolve().parent / "data"


@pytest.mark.parametrize("name", ["subset.cbq", "launch-v2.cbq"])
def test_roundtrip(tmp_path, name):
    original = bq.read_cbq(DATA / name, tags={})
    path = tmp_path / "copy.cbq"
    meta = {"sample": "Δ", "segment.0": "R1"}
    for frame in [original, original.slice(3, 9000), original.clear()]:
        bq.write_cbq(frame, path, metadata=meta, overwrite=True)
        info = bq.inspect_cbq(path)
        assert info.version == 2
        assert info.metadata == meta
        assert info.num_records == frame.height
        assert_frame_equal(
            bq.read_cbq(path, tags={}),
            frame.with_columns(
                pl.int_range(pl.len(), dtype=pl.UInt64).alias("record_id")
            ),
        )


def test_segments(tmp_path):
    path = tmp_path / "many.cbq"
    frame = pl.DataFrame(
        {
            "sequence_3": ["T", "G"],
            "sequence_1": ["aN", ""],
            "sequence_2": ["!", "C"],
            "flag": pl.Series([2**64 - 1, 0], dtype=pl.UInt64),
            "length_1": pl.Series([99, 99], dtype=pl.UInt32),
            "tags": [b"", b"CBZACGT\0"],
        }
    )
    bq.write_cbq(frame, path)
    info = bq.inspect_cbq(path)
    assert info.num_segments == 3 and info.has_flags
    assert not info.has_qualities and not info.has_headers
    result = bq.read_cbq(path, tags={})
    assert result["length_1"].to_list() == [2, 0]
    assert_frame_equal(
        result.select(frame.drop("length_1").columns),
        frame.drop("length_1"),
    )


def test_lowercase_roundtrip(tmp_path):
    path = tmp_path / "mask.cbq"
    seqs = ["acgtACGTnNacgt", "ACGT", "acgtnnnnACGTacgt", "a"]
    bq.write_cbq(pl.DataFrame({"sequence_1": seqs}), path)
    assert bq.read_cbq(path)["sequence_1"].to_list() == seqs


@pytest.mark.parametrize(
    "bad",
    [
        {"sequence_1": ["ü"]},
        {"quality_1": [b""]},
        {"tags": [b"bad"]},
    ],
)
def test_invalid_values(tmp_path, bad):
    path = tmp_path / "out.cbq"
    path.write_bytes(b"old")
    frame = pl.DataFrame({"sequence_1": ["A"], **bad})
    with pytest.raises(FileExistsError):
        bq.write_cbq(frame, path)
    with pytest.raises(ValueError, match=f"{next(iter(bad))}.*row 0"):
        bq.write_cbq(frame, path, overwrite=True)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(sys.platform == "win32", reason="requires RLIMIT_FSIZE")
def test_index_write_failure(tmp_path):
    path = tmp_path / "existing.cbq"
    path.write_bytes(b"old")
    # Allow the empty file header but fail while emitting its index.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import resource, signal, sys
import binseq, polars as pl
frame = pl.DataFrame(schema={"sequence_1":pl.String})
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (64,64))
try:
    binseq.write_cbq(frame, sys.argv[1], overwrite=True)
except OSError:
    pass
else:
    raise AssertionError("expected a write failure")
""",
            str(path),
        ],
        check=True,
    )
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_output_mode_respects_umask(tmp_path):
    frame = pl.DataFrame({"sequence_1": ["ACGT"]})
    path = tmp_path / "out.cbq"
    old = os.umask(0o022)
    try:
        bq.write_cbq(frame, path)
        assert path.stat().st_mode & 0o777 == 0o644
        bq.write_cbq(frame, path, overwrite=True)
        assert path.stat().st_mode & 0o777 == 0o644
    finally:
        os.umask(old)


def test_parallel_groups_keep_order_and_first_error(tmp_path):
    # ~40 MB of sequence spans several parallel groups of at least 4 MiB each.
    n = 200_000
    seqs = pl.Series("sequence_1", ["ACGT" * 50]).extend_constant("ACGT" * 50, n - 1)
    frame = (
        pl.DataFrame([seqs])
        .with_columns(
            pl.int_range(n).cast(pl.String).alias("sequence_1") + pl.col("sequence_1")
        )
        .with_columns(pl.col("sequence_1").str.replace_all(r"\d", "A"))
    )
    out = tmp_path / "big.cbq"
    bq.write_cbq(frame, out)
    assert_frame_equal(bq.read_cbq(out).select("sequence_1"), frame)

    bad = frame.with_columns(
        pl.when(pl.int_range(n).is_in([150_000, 30_000]))
        .then(pl.lit("é"))
        .otherwise(pl.col("sequence_1"))
        .alias("sequence_1")
    )
    with pytest.raises(ValueError, match="row 30000 "):
        bq.write_cbq(bad, tmp_path / "bad.cbq", overwrite=True)
