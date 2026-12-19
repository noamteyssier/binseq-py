import gzip
import importlib.util
from pathlib import Path

import polars as pl

import binseq

_path = Path(__file__).resolve().parents[1] / "examples" / "sgcount.py"
_spec = importlib.util.spec_from_file_location("sgcount", _path)
assert _spec and _spec.loader
sgcount = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sgcount)

LIBRARY = {"x": "ACGTACGT", "y": "ACGTACGA", "z": "TTTTGGGG"}
TAIL = "CCCCCCCC"
READS = [
    "GG" + "ACGTACGT" + TAIL,  # x exact
    "GG" + "ACGTACGC" + TAIL,  # one-off of both x and y: ambiguous, unmatched
    "GG" + "TTTAGGGG" + TAIL,  # z one-off
    "G" + "TTTTGGGG" + TAIL,  # z shifted -1
    "GGG" + "ACGTACGA" + TAIL,  # y shifted +1
]


def _rc(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def test_sgcount(tmp_path):
    lib = tmp_path / "lib.fa.gz"
    with gzip.open(lib, "wt") as fh:
        fh.writelines(f">{k}\n{v}\n" for k, v in LIBRARY.items())
    binseq.write_cbq(pl.DataFrame({"sequence_1": READS}), tmp_path / "fw.cbq")
    rc = pl.DataFrame({"sequence_1": [_rc(r) for r in READS]})
    binseq.write_cbq(rc, tmp_path / "rc.cbq")

    out = tmp_path / "out.tsv"
    sgcount.main(
        ["-l", str(lib), "-i", str(tmp_path / "fw.cbq"), "-a", "2", "-o", str(out)]
    )
    assert pl.read_csv(out, separator="\t").rows() == [("x", 1), ("y", 1), ("z", 2)]

    args = ["-l", str(lib), "-i", str(tmp_path / "rc.cbq"), "-a", "2", "-r"]
    sgcount.main([*args, "-x", "-p", "-z", "-o", str(out)])
    assert pl.read_csv(out, separator="\t").rows() == [("x", 1), ("y", 0), ("z", 0)]
