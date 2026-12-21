import gzip
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import binseq

DATA = Path(__file__).resolve().parent / "data"
CBQ = DATA / "subset.cbq"


def fastq(mate):
    with gzip.open(DATA / f"subset_R{mate}.fastq.gz") as stream:
        for header, sequence, _, quality in zip(*[iter(stream)] * 4, strict=True):
            yield header[1:-1], sequence[:-1].decode(), quality[:-1]


def test_paired_fastq_roundtrip():
    frame = binseq.read_cbq(CBQ)
    assert frame["record_id"].to_list() == list(range(frame.height))
    for mate in (1, 2):
        assert frame[f"sequence_{mate}"].str.len_bytes().equals(frame[f"length_{mate}"])
    # The two fixtures differ in block order. Preserve multiplicity and pairing.
    expected = Counter(a + b for a, b in zip(fastq(1), fastq(2), strict=True))
    columns = [
        f"{field}_{i}" for i in (1, 2) for field in ("header", "sequence", "quality")
    ]
    assert Counter(frame.select(columns).iter_rows()) == expected


def test_lazy_projection(monkeypatch):
    projected = []
    native = binseq._FilteredScan

    def trace(path, inputs, names, patterns, tags):
        projected.append(inputs)
        return native(path, inputs, names, patterns, tags)

    monkeypatch.setattr(binseq, "_FilteredScan", trace)
    q = binseq.scan_cbq(CBQ).select(pl.col("length_2").mean())
    assert projected == []
    assert q.collect().item() == 90
    assert projected == [["length_2"]]


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_filters_and_limits(engine):
    q = binseq.scan_cbq(CBQ)
    predicate = pl.col("record_id") % 7 == 0
    for query, count in [
        (q.head(1000).filter(predicate), 143),
        (q.filter(predicate).head(1000), 1000),
    ]:
        result = query.select("record_id", "length_2").collect(engine=engine)
        assert result["record_id"].to_list() == [7 * i for i in range(count)]
    assert q.head(0).collect(engine=engine).schema == q.collect_schema()
    assert q.select(pl.len()).collect(engine=engine).item() == 24893
    filtered = q.filter(pl.col("sequence_1").str.starts_with("CG")).select("header_2")
    expected = (
        q.collect()
        .filter(pl.col("sequence_1").str.starts_with("CG"))
        .select("header_2")
    )
    assert_frame_equal(filtered.collect(engine=engine), expected)


def test_invalid_file(tmp_path):
    path = tmp_path / "bad.cbq"
    path.write_bytes(b"invalid")
    with pytest.raises(OSError):
        binseq.scan_cbq(path)


def test_gc_fraction():
    reads = pl.DataFrame({"seq": ["GCAN", "gc", "", None]})
    assert reads.select(binseq.gc_fraction("seq")).to_series().to_list() == [
        0.5,
        1.0,
        None,
        None,
    ]
    q = binseq.scan_cbq(CBQ).select(binseq.gc_fraction(pl.col("sequence_1")))
    assert q.head(1).collect().item() == pytest.approx(13 / 28)


def test_v2_tags_and_absent_quality():
    reads = binseq.scan_cbq(DATA / "launch-v2.cbq", tags={})
    assert "quality_1" not in reads.collect_schema()
    assert reads.select(
        "record_id", "sequence_1", "header_1", "tags"
    ).collect().rows() == [(i, "ACTNG!", b"read", b"CBZACGT\x00") for i in range(6)]


@pytest.mark.parametrize(
    "name,version,count", [("subset.cbq", 1, 24893), ("launch-v2.cbq", 2, 6)]
)
def test_inspect(name, version, count):
    path = DATA / name
    info = binseq.inspect_cbq(str(path))
    frame = binseq.read_cbq(path)
    assert info.version == version
    assert info.num_records == count == frame.height
    assert info.num_segments == len(frame.select("^sequence_.*$").columns)
    assert info.has_flags == ("flag" in frame)
    assert info.has_headers == ("header_1" in frame)
    assert info.has_qualities == ("quality_1" in frame)
    assert info.num_blocks > 0
    if version == 2:
        assert info.num_blocks == 2


def test_inspect_requires_index(tmp_path):
    path = tmp_path / "truncated.cbq"
    path.write_bytes(CBQ.read_bytes()[:-10])
    with pytest.raises(OSError):
        binseq.inspect_cbq(path)


def test_inspect_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        binseq.inspect_cbq(tmp_path / "missing.cbq")


def test_inspect_ignores_block_size_cap(tmp_path):
    data = bytearray(CBQ.read_bytes())
    data[24:32] = (1 << 62).to_bytes(8, "little")  # header block_size
    path = tmp_path / "huge_block.cbq"
    path.write_bytes(data)
    assert binseq.inspect_cbq(path).num_records == 24893


def test_multi_file_scan(tmp_path):
    copy = tmp_path / "copy.cbq"
    copy.write_bytes(CBQ.read_bytes())
    one = binseq.read_cbq(CBQ)
    both = binseq.read_cbq([CBQ, copy], include_file_paths="path")
    assert both.height == 2 * one.height
    assert both["path"].unique(maintain_order=True).to_list() == [str(CBQ), str(copy)]
    # record_id restarts per file; rows keep file order.
    assert_frame_equal(both.drop("path")[one.height :], one)
    # Filters and limits still push into each file.
    hits = binseq.scan_cbq([CBQ, copy]).filter(binseq.grep("sequence_1", "ACGTAC"))
    assert (
        hits.collect().height
        == 2 * one.filter(binseq.grep("sequence_1", "ACGTAC")).height
    )
    assert binseq.scan_cbq([CBQ, copy]).head(3).collect().height == 3


def test_multi_file_scan_errors():
    with pytest.raises(ValueError, match="at least one"):
        binseq.scan_cbq([])
    with pytest.raises(ValueError, match="differs"):
        binseq.scan_cbq([CBQ, DATA / "launch-v2.cbq"])
    with pytest.raises(ValueError, match="already exists"):
        binseq.scan_cbq(CBQ, include_file_paths="sequence_1")


def test_thread_limit_env():
    def run(env):
        code = "import binseq; print(binseq.thread_pool_size())"
        return subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
        )

    assert run({"BINSEQ_MAX_THREADS": "3"}).stdout.strip() == "3"
    assert "positive integer" in run({"BINSEQ_MAX_THREADS": "0"}).stderr
