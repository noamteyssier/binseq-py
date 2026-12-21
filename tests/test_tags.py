import polars as pl
import pytest

import binseq as bq
from test_write import DATA


def test_types_and_nulls():
    df = pl.DataFrame(
        {
            "bc": ["ACGT", None, ""],
            "id": pl.Series([3, -300, None], dtype=pl.Int32),
            "q": [0.5, None, None],
        }
    )
    out = df.select(bq.tags(CB="bc", BI="id", rq="q"))["tags"].to_list()
    assert out == [
        b"CBZACGT\0BIC\x03rqf\x00\x00\x00\x3f",
        b"BIs\xd4\xfe",
        b"CBZ\0",
    ]


def test_base_appends():
    df = pl.DataFrame({"tags": [b"", b"NMC\x01", None], "bc": ["A", "C", "G"]})
    out = df.select(bq.tags("tags", CB="bc"))["tags"].to_list()
    assert out == [b"CBZA\0", b"NMC\x01CBZC\0", b"CBZG\0"]


def test_barcode_roundtrip(tmp_path):
    reads = bq.scan_cbq(DATA / "subset.cbq").head(500)
    first = reads.select("sequence_1").collect()["sequence_1"]
    barcodes = sorted({s[:8] for s in first.to_list()[:20]})
    path = tmp_path / "tagged.cbq"
    hits = bq.match_patterns(pl.col("sequence_1").str.slice(0, 8), barcodes)
    reads.with_columns(bq.tags("tags", BC=hits.list.first())).drop("record_id").pipe(
        bq.sink_cbq, path
    )
    tagged = bq.read_cbq(path)
    expected = [
        b"" if barcodes.count(s[:8]) == 0 else b"BCC" + bytes([barcodes.index(s[:8])])
        for s in first.to_list()
    ]
    assert tagged["tags"].to_list() == expected
    assert any(expected) and not all(expected)


@pytest.mark.parametrize(
    ("kwargs", "frame", "error", "match"),
    [
        ({"C": "x"}, {"x": [1]}, ValueError, "invalid tag key"),
        (
            {"base": "t", "CB": "x"},
            {"t": [b"CBZA\0"], "x": ["C"]},
            Exception,
            "already set",
        ),
        ({"CB": "x"}, {"x": ["A\0"]}, Exception, "NUL"),
        ({"NM": "x"}, {"x": [2**33]}, Exception, "BAM integer"),
        ({"NM": "x"}, {"x": [True]}, Exception, "String, integer or float"),
        ({"base": "t"}, {"t": [b"bad"]}, Exception, "tags at row 0"),
    ],
)
def test_errors(kwargs, frame, error, match):
    with pytest.raises(error, match=match):
        pl.DataFrame(frame).select(bq.tags(**kwargs))
