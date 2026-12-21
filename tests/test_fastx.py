import gzip
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import binseq

DATA = Path(__file__).resolve().parent / "data"
R1, R2 = DATA / "subset_R1.fastq.gz", DATA / "subset_R2.fastq.gz"


def records(path):
    with gzip.open(path) as stream:
        return list(zip(*[iter(stream.read().splitlines())] * 4, strict=True))


def test_paired_in_order(tmp_path):
    out = tmp_path / "paired.cbq"
    binseq.encode_cbq([R1, R2], out, threads=4, metadata={"segments": "R1,R2"})
    frame = binseq.read_cbq(out)
    assert binseq.inspect_cbq(out).metadata["segments"] == "R1,R2"
    for mate, path in ((1, R1), (2, R2)):
        expected = records(path)
        assert frame[f"header_{mate}"].to_list() == [r[0][1:] for r in expected]
        assert frame[f"sequence_{mate}"].to_list() == [r[1].decode() for r in expected]
        assert frame[f"quality_{mate}"].to_list() == [r[3] for r in expected]


def test_interleaved_and_options(tmp_path):
    mixed = tmp_path / "mixed.fastq"
    mixed.write_bytes(
        b"".join(
            b"\n".join(a + b) + b"\n"
            for a, b in zip(records(R1), records(R2), strict=True)
        )
    )
    binseq.encode_cbq([R1, R2], tmp_path / "paired.cbq")
    binseq.encode_cbq(mixed, tmp_path / "mixed.cbq", interleaved=2)
    assert_frame_equal(
        binseq.read_cbq(tmp_path / "mixed.cbq"),
        binseq.read_cbq(tmp_path / "paired.cbq"),
    )
    bare = tmp_path / "bare.cbq"
    binseq.encode_cbq(R1, bare, headers=False, qualities=False)
    assert binseq.scan_cbq(bare).collect_schema().names() == [
        "record_id",
        "length_1",
        "sequence_1",
        "tags_other",
    ]


def test_groups_concatenate(tmp_path):
    binseq.encode_cbq([R1, R2], tmp_path / "pair.cbq")
    pair = binseq.read_cbq(tmp_path / "pair.cbq").drop("record_id")
    binseq.encode_cbq(
        [(R1, R2), (R2, R1), (R1, R2)], tmp_path / "groups.cbq", threads=4
    )
    groups = binseq.read_cbq(tmp_path / "groups.cbq")
    assert groups["record_id"].to_list() == list(range(3 * pair.height))
    swapped = pair.select(
        pl.col(c.replace("_1", "_X").replace("_2", "_1").replace("_X", "_2")).alias(c)
        for c in pair.columns
    )
    assert_frame_equal(groups.drop("record_id"), pl.concat([pair, swapped, pair]))


def test_fasta(tmp_path):
    fasta = tmp_path / "reads.fa"
    fasta.write_text(">a\nACGT\n>b\nGGCCA\n")
    out = tmp_path / "reads.cbq"
    binseq.encode_cbq(fasta, out)  # FASTA stores no qualities
    frame = binseq.read_cbq(out)
    assert "quality_1" not in frame.columns
    assert frame["sequence_1"].to_list() == ["ACGT", "GGCCA"]
    assert frame["header_1"].to_list() == [b"a", b"b"]


def test_errors(tmp_path):
    out = tmp_path / "out.cbq"
    out.touch()
    with pytest.raises(FileExistsError):
        binseq.encode_cbq(R1, out)
    with pytest.raises(ValueError, match="at least one"):
        binseq.encode_cbq([], tmp_path / "x.cbq")
    with pytest.raises(ValueError, match="one file per group"):
        binseq.encode_cbq([R1, R2], tmp_path / "x.cbq", interleaved=2)
    with pytest.raises(ValueError, match="segments"):
        binseq.encode_cbq([R1, R2], tmp_path / "x.cbq", metadata={"segments": "R1"})
    short = tmp_path / "short.fastq"
    short.write_bytes(b"\n".join(records(R2)[0]) + b"\n")
    with pytest.raises(OSError, match="record set sizes"):
        binseq.encode_cbq([R1, short], tmp_path / "x.cbq")
    fasta = tmp_path / "reads.fa"
    fasta.write_text(">a\nACGT\n")
    with pytest.raises(OSError, match="mix FASTA and FASTQ"):
        binseq.encode_cbq([[fasta], [R1]], tmp_path / "x.cbq")
    with pytest.raises(ValueError, match="same number"):
        binseq.encode_cbq([[R1, R2], [R1]], tmp_path / "x.cbq")
    mixed_kinds: list = [R1, [R2]]
    with pytest.raises(TypeError, match="mixes"):
        binseq.encode_cbq(mixed_kinds, tmp_path / "x.cbq")
    # Failed encodes leave no output or temporary files behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "out.cbq",
        "reads.fa",
        "short.fastq",
    ]
