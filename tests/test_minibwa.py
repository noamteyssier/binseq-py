import importlib
import pickle
import random
import sys
from pathlib import Path

import polars as pl
import pytest

from binseq import revcomp, scan_cbq, write_cbq

pytest.importorskip("binseq_minibwa", reason="needs binseq[minibwa]")
from binseq.minibwa import Index  # noqa: E402

RNG = random.Random(7)
GENOME = {name: "".join(RNG.choices("ACGT", k=20_000)) for name in ("chrB", "chrA")}


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    fasta = tmp_path_factory.mktemp("minibwa") / "ref.fa"
    fasta.write_text("".join(f">{name}\n{seq}\n" for name, seq in GENOME.items()))
    return Index.build(fasta)


def pairs(n, insert=400):
    rows = []
    for i in range(n):
        ref = RNG.choice(list(GENOME))
        start = RNG.randrange(20_000 - insert)
        fragment = GENOME[ref][start : start + insert]
        rows.append((fragment[:100], fragment[-100:], ref, start, start + insert))
    schema = ["sequence_1", "sequence_2", "ref", "start", "end"]
    return pl.DataFrame(rows, schema=schema, orient="row").with_columns(
        revcomp("sequence_2")
    )


def test_pairs_map_to_their_origin(index):
    assert index.contigs == ["chrB", "chrA"]
    reads = pairs(3000)
    query = reads.lazy().select(index.map("sequence_1", "sequence_2"))
    got = query.collect().unnest("alignment")
    assert got.schema == query.unnest("alignment").collect_schema()
    assert got.schema["ref_1"] == pl.Enum(["chrB", "chrA"])

    for i in (1, 2):
        assert got[f"ref_{i}"].cast(pl.String).equals(reads["ref"])
        assert (got[f"cigar_{i}"] == "100M").all()
        assert (got[f"mapq_{i}"] >= 30).all()
    assert got["pos_1"].equals(reads["start"])
    assert got["end_2"].equals(reads["end"])
    assert not got["reverse_1"].any() and got["reverse_2"].all()
    assert got["proper_pair"].all()

    # Results do not depend on batches or the engine.
    parts = [
        part.select(index.map("sequence_1", "sequence_2"))
        for part in reads.iter_slices(701)
    ]
    assert pl.concat(parts).unnest("alignment").equals(got)
    assert query.collect(engine="streaming").unnest("alignment").equals(got)


def test_scan_filter_and_limit(index, tmp_path):
    reads = pairs(500)
    write_cbq(reads.select("sequence_1", "sequence_2"), tmp_path / "reads.cbq")
    query = scan_cbq(tmp_path / "reads.cbq").select(
        "record_id", index.map("sequence_1", "sequence_2")
    )
    every = query.unnest("alignment").collect()
    assert every["pos_1"].equals(reads["start"])
    hits = query.unnest("alignment").filter(pl.col("ref_1") == "chrA")
    assert hits.collect().equals(every.filter(pl.col("ref_1") == "chrA"))
    assert query.unnest("alignment").head(10).collect().equals(every.head(10))


def test_cigar_and_strand(index):
    ref = GENOME["chrA"]
    junk = "".join(RNG.choices("ACGT", k=30))
    reads = pl.DataFrame(
        {
            "seq": [
                ref[1000:1060] + ref[1063:1120],  # 3-base deletion
                junk + ref[5000:5100],  # soft clip
                junk + ref[5000:5100],  # the same, reverse complemented below
                "".join(RNG.choices("ACGT", k=100)),
            ]
        }
    ).with_row_index()
    reads = reads.with_columns(
        pl.when(pl.col("index") == 2).then(revcomp("seq")).otherwise("seq").alias("seq")
    )
    got = reads.select(index.map("seq")).unnest("alignment")
    assert "proper_pair" not in got.columns
    deletion, forward, reverse, unmapped = got.rows()
    assert deletion[1:4] == (1000, 1120, False)
    assert "3D" in deletion[5]
    # A chance match can extend the alignment into the clipped bases.
    assert forward[2] == reverse[2] == 5100
    assert forward[5].endswith("M") and "S" in forward[5]
    # The CIGAR is in reference orientation, so it does not change with the strand.
    assert forward[5] == reverse[5]
    assert (forward[3], reverse[3]) == (False, True)
    assert unmapped == (None,) * 6


def test_null_and_empty_reads(index):
    reads = pairs(4)
    first, second = reads["sequence_1"].to_list(), reads["sequence_2"].to_list()
    first[1], second[2], first[3], second[3] = None, "", "", None
    df = pl.DataFrame({"a": first, "b": second})
    got = df.select(index.map("a", "b")).unnest("alignment")
    assert got["pos_1"].to_list() == [reads["start"][0], None, reads["start"][2], None]
    assert got["end_2"].to_list() == [reads["end"][0], reads["end"][1], None, None]
    assert got["proper_pair"].to_list() == [True, False, False, False]
    assert df.head(0).select(index.map("a", "b")).height == 0


def test_insert_size(index):
    reads = pairs(20, insert=2000)

    def proper(**options):
        got = reads.select(index.map("sequence_1", "sequence_2", **options))
        return got.unnest("alignment")["proper_pair"]

    assert not proper().any()
    assert proper(insert_size=(2000, 100)).all()
    with pytest.raises(ValueError, match="insert size mean"):
        proper(insert_size=(0, 100))
    with pytest.raises(TypeError, match="deviation"):
        proper(insert_size=(400, 1.5))


def test_repeats_spread_over_copies(tmp_path):
    def bases(n):
        return "".join(RNG.choices("ACGT", k=n))

    # Two copies of a 300-base repeat, 2,300 bases apart.
    repeat = bases(300)
    fasta = tmp_path / "repeat.fa"
    fasta.write_text(f">a\n{bases(2000)}{repeat}{bases(2000)}{repeat}{bases(2000)}\n")
    starts = [RNG.randrange(200) for _ in range(400)]
    reads = pl.DataFrame({"seq": [repeat[i : i + 100] for i in starts]})
    got = reads.with_columns(Index.build(fasta).map("seq")).unnest("alignment")
    assert (got["mapq_1"] == 0).all()
    assert 120 < got.filter(pl.col("pos_1") < 4000).height < 280
    # The same sequence always maps to the same copy.
    assert got.unique(["seq", "pos_1"]).height == reads["seq"].n_unique()


def test_index_files(index, tmp_path):
    copy = pickle.loads(pickle.dumps(index))
    assert copy.contigs == index.contigs

    with pytest.raises(FileExistsError, match="overwrite=True"):
        Index.build(index.prefix)
    with pytest.raises(FileNotFoundError):
        Index.build(tmp_path / "missing.fa")
    with pytest.raises(FileNotFoundError):
        Index(tmp_path / "missing")

    for suffix in (".l2b", ".mbw"):
        for name in (".l2b", ".mbw"):
            data = (index.prefix.parent / f"ref.fa{name}").read_bytes()
            kept = data[: len(data) // 2] if name == suffix else data
            (tmp_path / f"cut{name}").write_bytes(kept)
        with pytest.raises(OSError, match="Invalid minibwa index"):
            Index(tmp_path / "cut")

    # minibwa itself crashes on an empty reference and on mismatched files.
    (tmp_path / "empty.fa").write_text("")
    with pytest.raises(RuntimeError, match="could not index"):
        Index.build(tmp_path / "empty.fa")
    assert not list(tmp_path.glob("empty.fa.*"))
    (tmp_path / "ok.fa").write_text(">a\n" + GENOME["chrA"])
    Index.build(tmp_path / "ok.fa")
    (tmp_path / "ok.fa.mbw").write_bytes(Path(f"{index.prefix}.mbw").read_bytes())
    with pytest.raises(OSError, match="Invalid minibwa index"):
        Index(tmp_path / "ok.fa")
    assert Index.build(tmp_path / "ok.fa", overwrite=True).contigs == ["a"]
    with pytest.raises(FileNotFoundError):
        Index.build(tmp_path / "ok.fa", tmp_path / "no" / "such" / "dir")
    assert not list(tmp_path.glob(".minibwa-*"))


def test_missing_extension(monkeypatch):
    monkeypatch.setitem(sys.modules, "binseq_minibwa", None)
    monkeypatch.delitem(sys.modules, "binseq.minibwa")
    with pytest.raises(ModuleNotFoundError, match=r"install binseq\[minibwa\]"):
        importlib.import_module("binseq.minibwa")
