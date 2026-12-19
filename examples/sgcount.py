"""Count sgRNA library hits in CBQ files, after sgcount, with binseq and Polars.

    uv run python examples/sgcount.py -l library.fa.gz -i a.cbq b.cbq [-g genes.tsv]

Each read's library-length window at the adapter offset is matched exactly or
by an unambiguous single substitution (ACGTN, seqhash), then shifted by +1 and
-1 if it misses.
The offset and read direction come from positional entropy unless given.
"""

import argparse
import gzip
import math
import sys
from pathlib import Path

import polars as pl

import binseq


def read_library(path):
    ids, seqs = [], []
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as fh:
        for line in map(str.strip, fh):
            if line.startswith(">"):
                ids.append(line[1:])
                seqs.append("")
            elif line:
                seqs[-1] += line
    lib = pl.DataFrame({"guide": ids, "seq": seqs})
    if lib.is_empty():
        raise ValueError("Empty library")
    if lib["seq"].is_duplicated().any():
        raise ValueError("Duplicate sequence in library")
    if lib["seq"].str.len_bytes().n_unique() != 1:
        raise ValueError("Library sequence sizes are inconsistent")
    return lib


def entropy(reads, seq):
    """Shannon entropy per position; N and other bases count toward all four."""
    comp = reads.pipe(binseq.base_composition, seq)
    rows = [[n + x for x in acgt] for _, *acgt, n in comp.iter_rows()]
    return [
        -sum(c / t * math.log(c / t) for c in r if c) if (t := sum(r)) else 0.0
        for r in rows
    ]


def find_offset(ref, obs, size):
    """Return (offset, reverse) minimizing entropy MSE against the library."""

    def best(arr):
        mse = [
            sum((a - b) ** 2 for a, b in zip(ref, arr[j : j + size])) / size
            for j in range(len(arr) - size + 1)
        ]
        return min(mse), mse.index(min(mse))

    fwd, rev = best(obs), best(obs[::-1])
    return (fwd[1], False) if fwd[0] < rev[0] else (rev[1], True)


def count_sample(path, lib, offset, reverse, recursion=True, segment=1, exact=False):
    """Return (per-guide counts, total reads) for one CBQ file."""
    size = len(lib["seq"][0])
    seq = pl.col(f"sequence_{segment}")
    if reverse:
        seq = binseq.revcomp(seq)
    # Unlike sgcount, a shift that runs off the read does not stop later shifts.
    shifts = [offset] + (
        [offset + 1] + [offset - 1] * (offset > 0) if recursion else []
    )
    # Library sequences are unique and equal-length, so each window has at
    # most one ID; the first shift with a hit wins.
    guide_id = pl.coalesce(
        binseq.match_patterns(
            seq.str.slice(s, size), lib["seq"], max_mismatches=0 if exact else 1
        ).list.first()
        for s in shifts
    )
    hits = (
        binseq.scan_cbq(path)
        .group_by(guide_id.alias("id"))
        .agg(n=pl.len())
        .collect(engine="streaming")
    )
    counts = (
        hits.drop_nulls("id")
        .join(lib.with_row_index("id"), on="id")
        .select("guide", "n")
    )
    return counts, hits["n"].sum()


def sample_names(paths):
    names = [Path(p).name.removesuffix(".cbq") for p in paths]
    if len(set(names)) == len(names):
        return names
    print("WARNING: duplicate basenames, using Sample.N", file=sys.stderr)
    return [f"Sample.{i}" for i in range(len(paths))]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-l", "--library", required=True, help="FASTA(.gz) of guides")
    p.add_argument("-i", "--inputs", required=True, nargs="+", help="CBQ files")
    p.add_argument("-n", "--names", nargs="+", help="sample names")
    p.add_argument("-o", "--output", help="output TSV [stdout]")
    p.add_argument("-g", "--genemap", help="TSV of gene<TAB>guide")
    p.add_argument("-a", "--offset", type=int, help="adapter offset [auto]")
    p.add_argument("-r", "--reverse", action="store_true", help="with -a: use RC")
    p.add_argument("-x", "--exact", action="store_true", help="no mismatches")
    p.add_argument("-p", "--no-position-recursion", action="store_true")
    p.add_argument("-s", "--subsample", type=int, default=5000)
    p.add_argument("--segment", type=int, default=1, help="read segment to count")
    p.add_argument("-z", "--include-zero", action="store_true")
    args = p.parse_args(argv)

    names = args.names or sample_names(args.inputs)
    if len(names) != len(args.inputs):
        p.error("provide one sample name per input")
    lib = read_library(args.library)
    size = len(lib["seq"][0])
    ref = entropy(lib.lazy(), "seq")

    table = lib.select("guide")
    if args.genemap:
        genes = pl.read_csv(
            args.genemap,
            separator="\t",
            has_header=False,
            new_columns=["Gene", "guide"],
        )
        if genes["guide"].is_duplicated().any():
            raise ValueError("Duplicate guide in gene map")
        table = table.join(genes, on="guide", how="left", maintain_order="left")
        if (missing := table.filter(pl.col("Gene").is_null())).height:
            raise ValueError(f"Missing guide in gene map: {missing['guide'][0]}")

    for path, name in zip(args.inputs, names):
        # Profiles span the longest read; sgcount sizes them from the first.
        head = binseq.scan_cbq(path).head(args.subsample)
        obs = entropy(head, f"sequence_{args.segment}")
        if len(obs) < size:
            raise ValueError("Library sequences are longer than the reads")
        if args.offset is None:
            offset, reverse = find_offset(ref, obs, size)
        else:
            offset, reverse = args.offset, args.reverse
        counts, total = count_sample(
            path, lib, offset, reverse,
            not args.no_position_recursion, args.segment, args.exact,
        )  # fmt: skip
        matched = counts["n"].sum()
        direction = "Reverse" if reverse else "Forward"
        print(
            f"{name}: offset {direction}({offset}); mapped {matched / max(total, 1):.3f}"
            f" [{matched} / {total}]",
            file=sys.stderr,
        )
        table = table.join(
            counts.rename({"n": name}), on="guide", how="left", maintain_order="left"
        ).with_columns(pl.col(name).fill_null(0))

    if not args.include_zero:
        table = table.filter(pl.sum_horizontal(names) > 0)
    table.rename({"guide": "Guide"}).write_csv(
        args.output or sys.stdout, separator="\t"
    )


if __name__ == "__main__":
    main()
