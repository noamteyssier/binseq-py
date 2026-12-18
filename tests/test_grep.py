from pathlib import Path

import polars as pl
import pytest

from binseq import grep, scan_cbq


def test_across_segments_and_overlaps():
    df = pl.DataFrame(
        {
            "a": ["ACAC", "AC", None, "A", ""],
            "b": ["", "CA", "AC", "C", None],
        }
    )
    targets = ["a", "b"]
    assert df.select(grep(targets, ["AC", "CA"])).to_series().to_list() == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert df.select(grep(targets, ["AC", "CA"], how="any")).to_series().to_list() == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert df.clear().select(grep(targets, "AC")).shape == (0, 1)


def test_composition_and_slices():
    df = pl.DataFrame(
        {
            "a": ["ACG", "CGT", "TCGT", "CGT", "CGTA"],
            "h": [b"r0", b"r1", b"r2", b"r3", b"r4"],
        }
    )
    expr = grep(pl.col("a").str.slice(0, 3), "ACG", rc=True) & ~grep("h", r"^r[34]$")
    assert df.slice(1, 3).filter(expr)["h"].to_list() == [b"r1"]
    assert df.select(grep("a", "A.G", mode="fixed").sum()).item() == 0


def test_sassy():
    df = pl.DataFrame({"seq": ["ACGT", "ACCT", "ACGGT", "AGT", "NNNN", "", None]})
    exact = grep("seq", "ACYT", max_edits=0)
    fuzzy = grep("seq", "ACGT", max_edits=1)
    inexact = grep("seq", "ACGT", max_edits=1, inexact=True)
    assert df.filter(exact)["seq"].to_list() == ["ACCT"]
    assert df.filter(fuzzy)["seq"].to_list() == ["ACGT", "ACCT", "ACGGT", "AGT"]
    assert df.filter(inexact)["seq"].to_list() == ["ACCT", "ACGGT", "AGT"]
    assert df.filter(grep("seq", "ACGT", max_edits=1, max_n_frac=1)).height == 5


@pytest.mark.parametrize(
    "patterns,options",
    [
        ([], {}),
        ("", {}),
        ("(", {}),
        ("A.C", {"rc": True}),
        (["ACG", "ACGT"], {"max_edits": 1}),
        ("A" * 65, {"max_edits": 1}),
        ("ACGT", {"max_edits": 1, "max_n_frac": 1.1}),
        ("ACGT", {"inexact": True}),
    ],
)
def test_invalid_patterns(patterns, options):
    with pytest.raises(ValueError):
        grep("seq", patterns, **options)


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_cbq_grep_counts(engine):
    reads = scan_cbq(Path(__file__).resolve().parent / "data/subset.cbq")
    both = ["sequence_1", "sequence_2"]
    first = grep("sequence_1", "CGGTATTG", max_edits=1)
    second = grep("sequence_2", "ACGCGGTT", max_edits=1)
    # Counts independently checked using bqtools grep -C.
    counts = reads.select(
        grep(both, ["CGGT", "ACGC"]).sum().alias("fixed"),
        grep(both, ["CGGTATTG", "ACGCGGTT"], max_edits=1).sum().alias("either_mate"),
        first.sum().alias("first"),
    ).collect(engine=engine)
    assert counts.row(0) == (24197, 376, 289)
    assert (
        reads.filter(first & second).select(pl.len()).collect(engine=engine).item()
        == 283
    )


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_bqtools_patterns(engine):
    reads = scan_cbq(Path(__file__).resolve().parent / "data/subset.cbq")
    both = ["sequence_1", "sequence_2"]
    # See tests/data/README.md for the corresponding bqtools invocations.
    patterns = {
        "either": grep(both, ["CGGT", "ACGC"], how="any"),
        "rc": grep(both, "CGGTATTG", rc=True),
        "regex": grep(both, "^CGG[TA]"),
        "iupac": grep(both, "CGGTATTN", max_edits=0),
        "edit": grep(both, "CGGTATTG", max_edits=1),
        "inexact": grep(both, "CGGTATTG", max_edits=1, inexact=True),
        "no_n": grep(both, "CGGTATTG", max_edits=1, max_n_frac=0),
    }
    counts = reads.select(expr.sum().alias(name) for name, expr in patterns.items())
    assert counts.collect(engine=engine).row(0) == (24425, 7, 105, 38, 383, 367, 383)
