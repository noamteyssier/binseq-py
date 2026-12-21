from pathlib import Path

import polars as pl
import pytest

from binseq import (
    count_patterns,
    grep,
    match_patterns,
    scan_cbq,
)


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


@pytest.mark.parametrize("binary", [True, False])
def test_single_literal_chunks(binary):
    values = ["a.c", "abc", "", None]
    if binary:
        values = [b"a.c", b"abc", b"", None]
    frame = pl.DataFrame({"seq": values})
    chunks = pl.concat([frame, frame], rechunk=False)
    hits = chunks.select(grep("seq", "a.c", mode="fixed")).to_series()
    assert hits.to_list() == [True, False, False, False] * 2


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_sequence_filter_gather(engine):
    from polars.testing import assert_frame_equal

    reads = scan_cbq(Path(__file__).resolve().parent / "data/subset.cbq")
    data = reads.collect()
    predicates = (
        grep("sequence_1", "CGG"),
        grep("sequence_1", "TT"),
        pl.col("record_id") >= 10000,
    )
    expected = data.filter(*predicates)
    assert expected.height > 0
    query = reads.filter(*predicates)
    assert_frame_equal(query.collect(engine=engine), expected)
    for names in [
        ["quality_2", "header_1"],
        ["sequence_1"],
        ["sequence_2", "record_id"],
    ]:
        assert_frame_equal(
            query.select(names).collect(engine=engine), expected.select(names)
        )
    empty = reads.filter(grep("sequence_1", "A" * 200))
    assert_frame_equal(empty.collect(engine=engine), data.clear())


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_literal_pushdown(monkeypatch, engine):
    import binseq
    from polars.testing import assert_frame_equal

    plans = []
    native = binseq._FilteredScan

    def trace(path, inputs, names, patterns, tags):
        plans.append(dict(patterns))
        return native(path, inputs, names, patterns, tags)

    monkeypatch.setattr(binseq, "_FilteredScan", trace)
    reads = scan_cbq(Path(__file__).resolve().parent / "data/subset.cbq")
    data = reads.collect()
    plans.clear()  # Unlimited plain scans also decode in parallel, without literals.
    first = grep("sequence_1", "CCG", rc=True)
    second = grep(pl.col("sequence_2"), "TT")
    bounds = (pl.col("record_id") >= 1000) & (pl.col("record_id") < 20000)
    expected = data.filter(first, second, bounds)
    assert expected.height > 0
    actual = reads.filter(first, second, bounds).collect(engine=engine)
    assert_frame_equal(actual, expected)
    assert plans == [{"sequence_1": "CGG", "sequence_2": "TT"}]

    # Other AND terms run in Polars on the records that survive the literal.
    for predicate in (
        first & grep("sequence_2", "^TT"),
        first & (pl.col("length_1") > 100) & pl.col("sequence_2").str.ends_with("A"),
    ):
        plans.clear()
        result = reads.filter(predicate).collect(engine=engine)
        assert_frame_equal(result, data.filter(predicate))
        assert plans == [{"sequence_1": "CGG"}]

    for predicate in (
        first | second,
        ~first,
        grep(pl.col("sequence_1").str.slice(0, 4), "CGG"),
        pl.col("sequence_1").str.starts_with("CGG"),
    ):
        plans.clear()
        result = reads.filter(predicate).collect(engine=engine)
        assert_frame_equal(result, data.filter(predicate))
        assert not any(plans)


def test_literal_validates_rejected_sequences():
    reads = scan_cbq(Path(__file__).resolve().parent / "data/invalid-utf8.cbq")
    with pytest.raises(ValueError, match="invalid UTF-8 in sequence_1 at record 1"):
        reads.filter(grep("sequence_1", "A" * 200)).collect()


def test_sequence_filter_without_index(tmp_path):
    # The parallel reader needs the index; the sequential fallback reports it.
    path = tmp_path / "truncated.cbq"
    path.write_bytes((Path(__file__).parent / "data/subset.cbq").read_bytes()[:-10])
    with pytest.raises(OSError, match="index"):
        scan_cbq(path).filter(grep("sequence_1", "CGG")).collect()


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_count_patterns_cbq(engine):
    reads = scan_cbq("tests/data/subset.cbq")
    targets = ["sequence_1", "sequence_2"]
    patterns = ["CGGT", "ACGC", "CGGTATTG"]
    # bqtools grep -x -P tests/data/subset.cbq CGGT ACGC CGGTATTG
    expected = [("CGGT", 24395), ("ACGC", 24227), ("CGGTATTG", 16)]
    query = reads.pipe(count_patterns, targets, patterns)
    assert query.collect(engine=engine).rows() == expected


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_count_library(engine):
    df = pl.DataFrame(
        {
            "x": ["xAAAA", "xA", None, "xAA", "x.", "xAA"],
            "y": [b"AA", b"A", b"AAA", None, b"", b"AA"],
            "keep": [True, True, True, True, True, False],
        }
    )
    reads = df.lazy().filter("keep")
    targets = [pl.col("x").str.slice(1), "y"]
    patterns = pl.Series(["AA", "AAA", "AA", ".", "a", "AAAAA"])
    names = pl.Series(list("abcdef"))
    query = reads.pipe(count_patterns, targets, patterns, names=names)
    result = query.collect(engine=engine)
    assert result.schema == {
        "name": pl.String,
        "pattern": pl.String,
        "count": pl.UInt64,
    }
    assert result.rows() == list(zip(names, patterns, [3, 2, 3, 1, 0, 0]))
    assert query.filter(pl.col("count") > 1).select("name").collect(engine=engine)[
        "name"
    ].to_list() == list("abc")
    empty = count_patterns(df.clear().lazy(), targets, patterns, names=names)
    assert empty.collect(engine=engine)["count"].to_list() == [0] * len(patterns)
    assert reads.pipe(count_patterns, "x", "missing", names="absent").collect(
        engine=engine
    ).rows() == [("absent", "missing", 0)]


@pytest.mark.parametrize(
    "patterns,names,error",
    [
        ([], None, ValueError),
        ([""], None, ValueError),
        (["A", None], None, TypeError),
        ("AA", [], ValueError),
        ("AA", [None], TypeError),
    ],
)
def test_invalid_library(patterns, names, error):
    with pytest.raises(error):
        count_patterns(pl.LazyFrame({"x": ["A"]}), "x", patterns, names=names)


def test_count_patterns_is_lazy():
    calls = []

    def trace(df):
        calls.append(df.height)
        return df

    reads = pl.LazyFrame({"seq": ["AA", "CC"]}).map_batches(trace)
    query = reads.pipe(count_patterns, "seq", ["A", "C"])
    assert query.collect_schema() == {"pattern": pl.String, "count": pl.UInt64}
    assert not calls
    assert query.collect().rows() == [("A", 1), ("C", 1)]
    assert calls == [2]


def test_match_pattern_ids():
    import pickle

    data = pl.DataFrame(
        {
            "a": ["xAAAA", "xA", None, "x.", None, "x"],
            "b": [b"AA", b"A", b"AAA", b"aa", None, b""],
        }
    )
    patterns = pl.Series(["AAA", "AA", ".", "AA", "A"])
    expr = match_patterns([pl.col("a").str.slice(1), "b"], patterns)
    expected = [[0, 1, 3, 4], [4], [0, 1, 3, 4], [2], [], []]
    frame = data.select(expr)
    assert frame.schema == {"pattern_id": pl.List(pl.UInt32)}
    assert frame["pattern_id"].to_list() == expected
    assert data.clear().select(expr).equals(frame.clear())
    assert (
        data.slice(1, 3)
        .select(pickle.loads(pickle.dumps(expr)))
        .equals(frame.slice(1, 3))
    )
    with pytest.raises(ValueError):
        match_patterns("a", [""])
    with pytest.raises(TypeError):
        match_patterns("a", pl.Series([None]))


@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_match_pattern_grouping(engine):
    library = pl.LazyFrame(
        {
            "pattern": ["CGGT", "ACGC", "A" * 200],
            "label": ["first", "second", "missing"],
        }
    ).with_row_index("pattern_id")
    targets = ["sequence_1", "sequence_2"]
    patterns = library.collect()["pattern"]
    reads = scan_cbq("tests/data/subset.cbq").filter(grep("sequence_1", "CGG"))
    hits = (
        reads.select(pl.col("record_id") % 2, match_patterns(targets, patterns))
        .explode("pattern_id", empty_as_null=False)
        .group_by("record_id", "pattern_id")
        .len()
        .group_by("pattern_id")
        .agg(pl.col("len").sum())
    )
    result = (
        library.join(hits, on="pattern_id", how="left", maintain_order="left")
        .select("label", pl.col("len").fill_null(0))
        .collect(engine=engine)
    )
    assert result["label"].to_list() == ["first", "second", "missing"]
    assert (
        result["len"].to_list()
        == reads.pipe(count_patterns, targets, patterns).collect()["count"].to_list()
    )


def _one_off_ids(seq, patterns):
    """Reference: per window, the unique pattern within one substitution."""
    unique = list(dict.fromkeys(patterns))
    hits = set()
    k = len(unique[0])
    for i in range(len(seq) - k + 1):
        window = seq[i : i + k]
        near = [p for p in unique if sum(a != b for a, b in zip(p, window)) <= 1]
        exact = [p for p in near if p == window]
        best = exact or near
        if len(best) == 1:
            hits.update(j for j, p in enumerate(patterns) if p == best[0])
    return sorted(hits)


def test_match_patterns_one_mismatch():
    # ACGT/ACGA are one apart: ACGC is ambiguous, exact ACGA wins over ACGT.
    patterns = ["ACGT", "ACGA", "TTTT", "ACGT"]
    reads = ["ACGT", "ACGC", "ACGA", "TTNT", "GGTTTAGG", "acgt", "ACG", "", None]
    df = pl.DataFrame({"seq": reads})
    got = df.select(match_patterns("seq", patterns, max_mismatches=1))
    expected = [_one_off_ids(r or "", patterns) for r in reads]
    assert got["pattern_id"].to_list() == expected
    assert expected[:5] == [[0, 3], [], [1], [2], [2]]

    lazy = df.lazy().pipe(count_patterns, "seq", patterns, max_mismatches=1)
    assert lazy.collect()["count"].to_list() == [1, 1, 2, 1]

    for bad in (["ACGT", "ACG"], ["acgt"], ["ACGR"]):
        with pytest.raises(ValueError, match="max_mismatches=1"):
            match_patterns("seq", bad, max_mismatches=1)
    with pytest.raises(ValueError, match="0 or 1"):
        match_patterns("seq", ["ACGT"], max_mismatches=2)


def test_large_batches_match_small_ones():
    """Rust splits a batch into parallel chunks, so rows must stay aligned."""
    seqs = scan_cbq("tests/data/subset.cbq").select("sequence_1").head(2500).collect()
    column = "sequence_1"
    exprs = [
        grep(column, ["CGG", "ACG"]),
        grep(column, ["CGG", "ACG"], how="any"),
        grep(column, "CG[TA]"),
        grep(column, "CGGTATTG", max_edits=2),
        match_patterns(column, ["CGG", "ACG", "CGG"]).alias("exact"),
        match_patterns(column, ["CGGTAT", "ACGCGG"], max_mismatches=1).alias("near"),
    ]
    for expr in exprs:
        whole = seqs.select(expr)
        parts = pl.concat([part.select(expr) for part in seqs.iter_slices(99)])
        assert whole.equals(parts)
        assert whole.to_series().n_unique() > 1
        assert seqs.head(0).select(expr).height == 0
