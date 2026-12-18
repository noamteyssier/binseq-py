"""Compare full-process R1 pattern counting with bqtools on Linux."""

import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def worker(mode, path, library):
    import binseq as bq
    import polars as pl

    patterns = Path(library).read_text().splitlines()
    if mode == "ids":
        hits = (
            bq.scan_cbq(path)
            .select(bq.match_patterns("sequence_1", patterns))
            .explode("pattern_id", empty_as_null=False)
            .group_by("pattern_id")
            .agg(pl.len().cast(pl.UInt64).alias("count"))
        )
        counts = (
            pl.LazyFrame({"pattern": patterns})
            .with_row_index("pattern_id")
            .join(hits, on="pattern_id", how="left", maintain_order="left")
            .select("pattern", pl.col("count").fill_null(0))
            .collect(engine="streaming")
        )
    else:
        source = path if mode == "native" else bq.scan_cbq(path)
        counts = bq.count_patterns_streaming(source, "sequence_1", patterns)
    total = bq.inspect_cbq(path).num_records
    counts.rename({"pattern": "name"}).with_columns(
        (pl.col("count") / total).alias("frac_total")
    ).write_csv(sys.stdout, separator="\t")


def compare(path, library, folder):
    threads = os.environ.get("THREADS", "4")
    env = dict(os.environ, POLARS_MAX_THREADS=threads, RAYON_NUM_THREADS=threads)
    commands = {
        mode: [sys.executable, __file__, mode, path, library]
        for mode in ("native", "lazy", "ids")
    }
    commands["cli"] = [
        os.environ.get("BQTOOLS", "bqtools"),
        "grep",
        "-T",
        threads,
        "-s",
        "1",
        "-x",
        "-P",
        "--file",
        library,
        path,
    ]
    stats = folder / "rss"
    output = folder / "counts.tsv"
    samples = {mode: [] for mode in commands}
    reference = None
    modes = list(commands)
    for run in range(6):
        for mode in modes:
            with output.open("wb") as sink:
                start = perf_counter()
                subprocess.run(
                    ["/usr/bin/time", "-f", "%M", "-o", stats, *commands[mode]],
                    env=env,
                    stdout=sink,
                    check=True,
                )
                elapsed = perf_counter() - start
            rows = [
                line.split("\t")[:2] for line in output.read_text().splitlines()[1:]
            ]
            if reference is None:
                reference = rows
            if rows != reference:
                raise ValueError(f"Pattern counts disagree for {mode}")
            if run:
                samples[mode].append((elapsed * 1000, int(stats.read_text()) / 1024))
        modes = modes[1:] + modes[:1]
    print("mode,median_ms,median_peak_mib")
    for mode, values in samples.items():
        ms, mib = map(median, zip(*values))
        print(f"{mode},{ms:.1f},{mib:.1f}")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        worker(*sys.argv[1:])
    elif len(sys.argv) == 3:
        with TemporaryDirectory() as tmp:
            compare(sys.argv[1], sys.argv[2], Path(tmp))
    else:
        sys.exit("Usage: python bench/patterns.py reads.cbq patterns.txt")
