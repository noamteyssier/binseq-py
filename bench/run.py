"""Run from the checkout with a wheel installed and GNU time available."""

import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from tempfile import TemporaryDirectory


def worker(task, source, output):
    import binseq as bq
    import polars as pl

    reads = bq.scan_cbq(source)
    if task == "length":
        return reads.select(pl.col("length_2").sum()).collect().item()
    if task == "full":
        return reads.collect().height
    targets = ["sequence_1", "sequence_2"]
    if task == "sink":
        bq.sink_cbq(reads.filter(bq.grep(targets, "CGGT")), output)
        return bq.inspect_cbq(output).num_records
    predicate = bq.grep(targets, "CGGTATTG", max_edits=1 if task == "fuzzy" else None)
    return reads.select(predicate.sum()).collect(engine="streaming").item()


def run(folder):
    fixture = Path(__file__).resolve().parents[1] / "tests/data/subset.cbq"
    tool = os.environ.get("BQTOOLS", "bqtools")
    env = dict(os.environ, POLARS_MAX_THREADS="4", RAYON_NUM_THREADS="4")
    stats = folder / "time"
    print("copies,task,result,seconds,peak_kib,records_per_second", flush=True)
    for copies in (1, 8, 32):
        source = folder / f"in{copies}.cbq"
        output = folder / f"out{copies}.cbq"
        subprocess.run(
            [tool, "cat", "-T", "4", "-o", source, *([fixture] * copies)], check=True
        )
        expected = {
            "length": 24893 * 90,
            "full": 24893,
            "sink": 24395,
            "exact": 16,
            "fuzzy": 383,
        }
        for task in (
            "length",
            "full",
            "exact",
            "fuzzy",
            "sink",
            "cli-exact",
            "cli-fuzzy",
        ):
            if task.startswith("cli-"):
                options = ["-z", "-k", "1"] if task == "cli-fuzzy" else []
                cmd = [tool, "grep", "-C", "-T", "4", *options, source, "CGGTATTG"]
            else:
                cmd = [sys.executable, __file__, task, source, output]
            start = perf_counter()
            result = int(
                subprocess.check_output(
                    ["/usr/bin/time", "-f", "%M", "-o", stats, *cmd], env=env
                )
            )
            seconds = round(perf_counter() - start, 5)
            name = task.removeprefix("cli-")
            assert result == expected[name] * copies
            kib = stats.read_text().strip()
            rate = round(24893 * copies / seconds)
            print(copies, task, result, seconds, kib, rate, sep=",", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with TemporaryDirectory() as temp:
            run(Path(temp))
    else:
        print(worker(*sys.argv[1:]))
