import polars as pl
import pytest

from binseq._write import Layout, buffers, layout, metadata_items


@pytest.mark.parametrize("n", [1, 2, 3, 255])
def test_layout(n):
    schema = pl.Schema({f"sequence_{i + 1}": pl.String for i in range(n)})
    assert layout(schema) == Layout(n, False, False, False, False)
    for i in range(n):
        schema[f"quality_{i + 1}"] = pl.Binary
        schema[f"header_{i + 1}"] = pl.Binary
    schema["flag"] = pl.UInt64
    schema["tags"] = pl.Binary
    assert layout(schema) == Layout(n, True, True, True, True)


@pytest.mark.parametrize(
    "extra,issue",
    [
        ({"sequence_3": pl.String}, "sequence_2"),
        ({"header_2": pl.Binary}, "header_1"),
        ({"quality_2": pl.Binary}, "quality_1"),
        ({"score": pl.Int64}, "score"),
        ({"flag": pl.Int64}, "UInt64"),
        ({"tags": pl.String}, "Binary"),
        ({"tags_other": pl.String}, "Binary"),
        ({"tags": pl.Binary, "tags_other": pl.Binary}, "both"),
        ({"CB": pl.String}, "unknown CBQ column CB"),
        ({"tag_1X": pl.String}, "unknown CBQ column tag_1X"),
        ({"tag_CBX": pl.String}, "unknown CBQ column tag_CBX"),
        ({"tag_XB": pl.Boolean}, "tag_XB.*Boolean"),
        ({"tag_XB": pl.List(pl.Int64)}, "tag_XB.*List"),
        ({"tag_XB": pl.Binary}, "tag_XB.*Binary"),
        ({"tag_XB": pl.Null}, "tag_XB.*Null"),
        ({"sequence_1": pl.Binary}, "String"),
    ],
)
def test_invalid_schema(extra, issue):
    with pytest.raises((TypeError, ValueError), match=issue):
        layout(pl.Schema({"sequence_1": pl.String, **extra}))


def test_metadata_and_values():
    assert metadata_items({"segment.0": "R1"}, 1) == [("segment.0", "R1")]
    with pytest.raises(ValueError, match="segment.1"):
        metadata_items({"segment.1": "R2"}, 1)
    with pytest.raises(TypeError, match="strings"):
        metadata_items({"sample": 1}, 1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="sequence_1.*row 21"):
        buffers(pl.DataFrame({"sequence_1": ["G", None]}), 20)


@pytest.mark.parametrize(
    "labels", ["R1", "R1,R1", "R1, R1", "R1,", "R1,..", "R1,a/b", "R1,a\\b"]
)
def test_segment_names(labels):
    with pytest.raises(ValueError, match="segments"):
        metadata_items({"segments": labels}, 2)
    assert metadata_items({"segments": "R1,R2"}, 2) == [("segments", "R1,R2")]
