import re
import struct

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

import binseq as bq
from test_write import DATA

INT = {"c": "<b", "C": "<B", "s": "<h", "S": "<H", "i": "<i", "I": "<I", "f": "<f"}
ENTRY = re.compile(
    rb"[A-Za-z][A-Za-z0-9](?:[AcC].|[sS]..|[iIf]....|[ZH][^\0]*\0|BC\x02\0\0\0..)", re.S
)


def aux(key, kind, value):
    data = struct.pack(INT[kind], value) if kind in INT else value + b"\0"
    return key.encode() + kind.encode() + data


def entries(tags):
    """Sorted entries of each record, checking that they cover all its bytes."""
    split = [ENTRY.findall(row) for row in tags]
    assert [b"".join(row) for row in split] == list(tags)
    return [sorted(row) for row in split]


def tagged(path, tags, **columns):
    """Write one record per raw tags value."""
    frame = pl.DataFrame({"sequence_1": ["A" * 10] * len(tags), "tags": tags})
    bq.write_cbq(frame.with_columns(**columns), path)
    return path


def raw(path):
    return bq.read_cbq(path, tags={})["tags"].to_list()


def blocks(path, tags):
    """Like `tagged`, with one block per record."""
    tagged(path, tags, header_1=pl.lit(b"h" * 700_000))
    assert bq.inspect_cbq(path).num_blocks == len(tags)
    return path


def rich(n):
    """Records mixing every tag type; XL first appears at record 60."""
    rows = []
    for i in range(n):
        row = [b"XHH1AE3\0", aux("NM", "i", i % 5), b"XAAq", b"fiBC\x02\0\0\0\x01\x02"]
        if i % 3:
            row.insert(i % 4, aux("CB", "Z", b"" if i % 7 == 0 else b"AC%d" % i))
        if i % 2:
            row.append(aux("rq", "f", i / 4))
        if i >= 60:
            row.append(aux("XL", "s", i))
        rows.append(b"".join(row))
    rows[5] = b""
    return rows


def test_read_types_and_nulls(tmp_path):
    ints = [("c", -5), ("C", 200), ("s", -300), ("S", 60000), ("i", -70000)]
    ints.append(("I", 2**32 - 1))
    path = tagged(
        tmp_path / "in.cbq",
        [aux("NM", k, v) for k, v in ints] + [b"CBZ\0rqf\0\0\0\x3f", b"CBZACGT\0", b""],
    )
    frame = bq.read_cbq(path)
    assert frame.columns[-4:] == ["tag_CB", "tag_NM", "tag_rq", "tags_other"]
    assert frame.schema["tag_CB"] == pl.String
    assert frame.schema["tag_NM"] == pl.Int64
    assert frame.schema["tag_rq"] == pl.Float32
    assert frame["tag_NM"].to_list() == [v for _, v in ints] + [None] * 3
    assert frame["tag_CB"].to_list() == [None] * 6 + ["", "ACGT", None]
    assert frame["tag_rq"].to_list() == [None] * 6 + [0.5, None, None]
    assert frame["tags_other"].to_list() == [b""] * 9
    reads = bq.scan_cbq(path)
    query = reads.filter(pl.col("tag_CB") == "ACGT").select("record_id")
    assert query.collect().item() == 7
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        reads.select("sequence_1", "tags").collect()


def test_write_types_and_nulls(tmp_path):
    path = tmp_path / "out.cbq"
    frame = pl.DataFrame(
        {
            "sequence_1": ["A", "C", "G"],
            "tag_CB": ["ACGT", None, ""],
            "tag_BI": pl.Series([3, -300, None], dtype=pl.Int32),
            "tag_rq": [0.5, None, None],
            "tag_f4": pl.Series([None, 1.5, None], dtype=pl.Float32),
        }
    )
    bq.write_cbq(frame, path)
    expected = [
        b"CBZACGT\0BIC\x03rqf\x00\x00\x00\x3f",
        b"BIs\xd4\xfef4f\x00\x00\xc0\x3f",
        b"CBZ\0",
    ]
    assert raw(path) == expected
    # Sliced, multi-chunk Arrow input, across validity bitmap bytes.
    chunks = pl.concat([frame] * 9, rechunk=False)
    for start, size in [(1, 20), (7, 9), (10, 1)]:
        for part in (chunks[start : start + size], chunks.rechunk()[start:][:size]):
            bq.write_cbq(part, path, overwrite=True)
            assert raw(path) == (expected * 9)[start : start + size]


@pytest.mark.parametrize(
    ("value", "stored"),
    [
        (0, b"C\x00"),
        (255, b"C\xff"),
        (256, b"S\x00\x01"),
        (-128, b"c\x80"),
        (-129, b"s\x7f\xff"),
        (2**32 - 1, b"I\xff\xff\xff\xff"),
        (-(2**31), b"i\x00\x00\x00\x80"),
    ],
)
def test_integer_limits(tmp_path, value, stored):
    path = tmp_path / "out.cbq"
    bq.write_cbq(pl.DataFrame({"sequence_1": ["A"], "tag_NM": [value]}), path)
    assert raw(path) == [b"NM" + stored]
    assert bq.read_cbq(path)["tag_NM"].to_list() == [value]


def test_nonfinite_floats(tmp_path):
    values = [float("inf"), float("-inf"), float("nan"), None, 3.4e38]
    frame = pl.DataFrame({"sequence_1": ["A"] * 5, "tag_rq": values})
    bq.write_cbq(frame, tmp_path / "out.cbq")
    expected = frame["tag_rq"].cast(pl.Float32)
    assert_series_equal(bq.read_cbq(tmp_path / "out.cbq")["tag_rq"], expected)


@pytest.mark.parametrize(
    ("column", "match"),
    [
        (pl.Series("tag_NM", [1, None, 2**32]), "row 2.*NM value 4294967296.*BAM"),
        (pl.Series("tag_NM", [1, None, -(2**31) - 1]), "row 2.*BAM integer"),
        (pl.Series("tag_NM", [1, None, 2**64 - 1], pl.UInt64), "row 2.*NM.*BAM"),
        (pl.Series("tag_rq", [1.0, None, 1e300]), "row 2.*rq value 1e.?300.*BAM float"),
        (pl.Series("tag_rq", [1.0, None, -1e39]), "row 2.*BAM float"),
        (pl.Series("tag_CB", ["A", None, "A\0"]), "tags at row 2: CB contains NUL"),
        (pl.Series("tags_other", [b"", b"", b"bad"]), "tags at row 2"),
        (pl.Series("tags_other", [b"", b"", None]), "tags_other.*null at row 2"),
    ],
)
def test_write_errors(tmp_path, column, match):
    # The bad row falls in a later batch, which must not reset the row number.
    n = 9000
    pad = pl.Series(column.name, [column[0]] * n, column.dtype)
    frame = pl.DataFrame([pl.Series("sequence_1", ["A"] * (n + 3)), pad.append(column)])
    with pytest.raises(ValueError, match=match.replace("row 2", f"row {n + 2}")):
        bq.write_cbq(frame, tmp_path / "out.cbq")


def test_lossless_copy(tmp_path):
    rows = rich(100)
    source = blocks(tmp_path / "in.cbq", rows[:3] + rows[60:62])
    reads = bq.scan_cbq(source, infer_tags_length=3)
    names = ["tag_CB", "tag_NM", "tag_rq", "tags_other"]
    assert reads.collect_schema().names()[-4:] == names
    bq.sink_cbq(reads, tmp_path / "out.cbq")
    assert entries(raw(tmp_path / "out.cbq"))[-1][-1] == b"rqf\0\0tA"
    # Integers are rewritten at their smallest width.
    narrow = [
        re.sub(rb"NMi(.)\0\0\0", rb"NMC\1", row, flags=re.S) for row in raw(source)
    ]
    assert entries(raw(tmp_path / "out.cbq")) == entries(narrow)


def test_other_tags_stay_byte_identical(tmp_path):
    rows = [b"NMi\x01\0\0\0CBZA\0XAAq", b"XAAzNMi\x02\0\0\0", b""]
    source = tagged(tmp_path / "in.cbq", rows)
    reads = bq.scan_cbq(source, tags={"CB": pl.String})
    others = [b"NMi\x01\0\0\0XAAq", b"XAAzNMi\x02\0\0\0", b""]
    assert reads.collect()["tags_other"].to_list() == others
    bq.sink_cbq(reads, tmp_path / "out.cbq")
    assert raw(tmp_path / "out.cbq") == [others[0] + b"CBZA\0", *others[1:]]


def test_edit_tags(tmp_path):
    source = tagged(tmp_path / "in.cbq", [b"CBZA\0NMC\x01UBZT\0", b"CBZC\0XAAq"])
    reads = bq.scan_cbq(source)
    out = tmp_path / "out.cbq"

    def write(frame):
        bq.sink_cbq(frame, out, overwrite=True)
        return raw(out)

    add = reads.with_columns(tag_BC=pl.lit("G"))
    assert write(add) == [b"CBZA\0NMC\x01UBZT\0BCZG\0", b"XAAqCBZC\0BCZG\0"]
    replace = reads.with_columns(tag_CB=pl.col("tag_CB").str.to_lowercase())
    assert write(replace) == [b"CBZa\0NMC\x01UBZT\0", b"XAAqCBZc\0"]
    for none in (None, pl.lit(None, pl.String)):
        null = reads.with_columns(tag_CB=none)
        assert write(null) == [b"NMC\x01UBZT\0", b"XAAq"]
        null = bq.scan_cbq(source, tags={}).with_columns(tag_CB=none)
        assert write(null) == [b"NMC\x01UBZT\0", b"XAAq"]
    assert write(reads.drop("tag_CB", "tag_UB")) == [b"NMC\x01", b"XAAq"]
    # A tag column wins over the same key in either raw column, also when null.
    base = bq.scan_cbq(source, tags={}).with_columns(tag_CB=pl.Series(["G", None]))
    for frame in (base, base.rename({"tags": "tags_other"})):
        assert write(frame) == [b"NMC\x01UBZT\0CBZG\0", b"XAAq"]


def test_inference_length(tmp_path):
    # Later blocks add a key, then a value that does not fit.
    rows = [b"CBZA\0", b"CBZC\0XLC\x01", b"CBC\x07"]
    path = blocks(tmp_path / "in.cbq", rows)
    first = bq.scan_cbq(path, infer_tags_length=1)
    assert first.collect_schema().names()[-2:] == ["tag_CB", "tags_other"]
    assert first.head(2).collect()["tags_other"].to_list() == [b"", b"XLC\x01"]
    for query in (first, first.head(3), first.select("tag_CB")):
        with pytest.raises(ValueError, match="tag CB of record 2.*tags="):
            query.collect()
    with pytest.raises(ValueError, match="tag CB of record 2.*tags="):
        bq.fetch_cbq(path, [2], infer_tags_length=1)
    second = bq.scan_cbq(path, infer_tags_length=2)
    assert second.collect_schema().names()[-3:] == ["tag_CB", "tag_XL", "tags_other"]
    for length in (3, 10_000, None):
        whole = bq.read_cbq(path, infer_tags_length=length)
        assert whole.columns[-2:] == ["tag_XL", "tags_other"]
        assert whole["tags_other"].to_list() == [b"CBZA\0", b"CBZC\0", b"CBC\x07"]


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5, "10"])
def test_invalid_inference_length(bad):
    with pytest.raises((TypeError, ValueError), match="infer_tags_length"):
        bq.scan_cbq(DATA / "launch-v2.cbq", infer_tags_length=bad)
    with pytest.raises((TypeError, ValueError), match="infer_tags_length"):
        bq.fetch_cbq(DATA / "launch-v2.cbq", [], infer_tags_length=bad)


@pytest.mark.parametrize(
    "other", [b"CBAx", b"CBHAE\0", b"CBBC\x02\0\0\0\1\2", b"CBC\1"]
)
def test_conflicting_kinds(tmp_path, other):
    rows = [b"CBZA\0NMC\x01", other]
    for path in [
        tagged(tmp_path / "in.cbq", rows),
        [tagged(tmp_path / f"{i}.cbq", [row]) for i, row in enumerate(rows)],
    ]:
        frame = bq.read_cbq(path)
        assert frame.columns[-2:] == ["tag_NM", "tags_other"]
        assert frame["tags_other"].to_list() == [b"CBZA\0", other]


def test_untyped_tags_are_not_inferred(tmp_path):
    rows = [b"XAAqXHHAE\0XBBC\x02\0\0\0\1\2XUZ\xff\0"]
    frame = bq.read_cbq(tagged(tmp_path / "in.cbq", rows))
    assert not any(name.startswith("tag_") for name in frame.columns)
    assert frame["tags_other"].to_list() == rows


def test_explicit_tags(tmp_path):
    path = tagged(tmp_path / "in.cbq", [b"XAAqXHHAE\0NMC\x01", b"XHZx\0", b""])
    tags = {"XH": pl.String, "XA": pl.String(), "zz": pl.Float32}
    frame = bq.read_cbq(path, tags=tags)
    assert frame.columns[-4:] == ["tag_XA", "tag_XH", "tag_zz", "tags_other"]
    assert frame["tag_XA"].to_list() == ["q", None, None]
    assert frame["tag_XH"].to_list() == ["AE", "x", None]
    assert frame["tag_zz"].to_list() == [None] * 3
    assert frame.schema["tag_zz"] == pl.Float32
    assert frame["tags_other"].to_list() == [b"NMC\x01", b"", b""]
    with pytest.raises(ValueError, match="tag NM of record 0"):
        bq.read_cbq(path, tags={"NM": pl.String})
    raw_frame = bq.read_cbq(path, tags={})
    assert raw_frame.columns[-1] == "tags" and "tags_other" not in raw_frame


@pytest.mark.parametrize(
    ("tags", "error"),
    [
        ({"C": pl.String}, ValueError),
        ({"1C": pl.String}, ValueError),
        ({"CB\n": pl.String}, ValueError),
        ({1: pl.String}, ValueError),
        ({"CB": pl.Int32}, TypeError),
        ({"CB": pl.Binary}, TypeError),
        ({"CB": str}, TypeError),
        (["CB"], TypeError),
    ],
)
def test_invalid_tags(tags, error):
    with pytest.raises(error, match="tag"):
        bq.scan_cbq(DATA / "launch-v2.cbq", tags=tags)


def test_several_files(tmp_path):
    paths = [
        tagged(tmp_path / "a.cbq", [b"CBZA\0"]),
        tagged(tmp_path / "b.cbq", [b"NMC\x01", b""]),
    ]
    frame = bq.read_cbq(paths, include_file_paths="path")
    assert frame["tag_CB"].to_list() == ["A", None, None]
    assert frame["tag_NM"].to_list() == [None, 1, None]
    assert bq.scan_cbq(paths).filter(pl.col("tag_NM") == 1).collect().height == 1


def test_fetch(tmp_path):
    path = tagged(tmp_path / "in.cbq", rich(100))
    frame = bq.read_cbq(path)
    ids = [99, 0, 5, 0, 61, 99, 7]
    assert_frame_equal(bq.fetch_cbq(path, ids), frame[ids])
    names = ["tag_NM", "sequence_1", "tag_CB"]
    assert_frame_equal(bq.fetch_cbq(path, ids, columns=names), frame[ids].select(names))
    explicit = bq.fetch_cbq(path, ids, columns=["tag_NM"], tags={"NM": pl.Int64})
    assert_frame_equal(explicit, frame[ids].select("tag_NM"))
    assert bq.fetch_cbq(path, ids, tags={})["tags"].to_list() == [
        raw(path)[i] for i in ids
    ]
    with pytest.raises(ValueError, match="Unknown CBQ column tags"):
        bq.fetch_cbq(path, ids, columns=["tags"])


def test_projection_is_lazy(tmp_path):
    # Corrupting the last column, tags, only breaks queries that need it.
    path = tagged(tmp_path / "in.cbq", [b"CBZ%d\0" % i for i in range(50)])
    good = bq.read_cbq(path)
    data = bytearray(path.read_bytes())
    data[data.index(b"CBQINDEX") - 1] ^= 1
    path.write_bytes(data)
    reads = bq.scan_cbq(path, tags={"CB": pl.String})
    names = ["record_id", "sequence_1"]
    assert_frame_equal(reads.select(names).collect(), good.select(names))
    assert_frame_equal(bq.fetch_cbq(path, [3], columns=names), good[[3]].select(names))
    for query in (reads.select("tag_CB"), reads.select("tags_other")):
        with pytest.raises(OSError):
            query.collect()


def test_scan_paths_agree(tmp_path):
    n = 9000  # more than one batch
    path = tagged(tmp_path / "in.cbq", rich(n))
    expected = bq.read_cbq(path)
    assert expected.columns[-5:] == [
        "tag_CB",
        "tag_NM",
        "tag_XL",
        "tag_rq",
        "tags_other",
    ]
    assert expected["tag_CB"].to_list() == [
        ("" if i % 7 == 0 else f"AC{i}") if i % 3 and i != 5 else None for i in range(n)
    ]
    assert expected["tag_NM"].to_list() == [i % 5 if i != 5 else None for i in range(n)]
    others = b"XHH1AE3\0XAAqfiBC\x02\0\0\0\x01\x02"
    assert expected["tags_other"].to_list() == [
        others if i != 5 else b"" for i in range(n)
    ]
    # Bytes after the index hide it from the memory-mapped reader only.
    unindexed = tmp_path / "unindexed.cbq"
    unindexed.write_bytes(path.read_bytes() + b"\0" * 64)
    with pytest.raises(OSError):
        bq.inspect_cbq(unindexed)
    names = ["tags_other", "tag_NM", "tag_CB"]
    for source in (path, unindexed):
        reads = bq.scan_cbq(source)
        for query in (
            reads,
            reads.head(n),
            reads.filter(bq.grep("sequence_1", "AAA")),
            reads.filter(pl.col("sequence_1").str.starts_with("A")),
        ):
            assert_frame_equal(query.collect(), expected)
            assert_frame_equal(query.select(names).collect(), expected.select(names))
        mixed = reads.filter(pl.col("sequence_1") != "", pl.col("tag_NM") == 3)
        assert_frame_equal(mixed.collect(), expected.filter(pl.col("tag_NM") == 3))


def test_barcode_roundtrip(tmp_path):
    reads = bq.scan_cbq(DATA / "subset.cbq").head(500)
    first = reads.select("sequence_1").collect()["sequence_1"]
    barcodes = sorted({s[:8] for s in first.to_list()[:20]})
    path = tmp_path / "tagged.cbq"
    hits = bq.match_patterns(pl.col("sequence_1").str.slice(0, 8), barcodes)
    reads.with_columns(tag_BC=hits.list.first()).drop("record_id").pipe(
        bq.sink_cbq, path
    )
    expected = [
        b"" if barcodes.count(s[:8]) == 0 else b"BCC" + bytes([barcodes.index(s[:8])])
        for s in first.to_list()
    ]
    assert raw(path) == expected
    assert any(expected) and not all(expected)
