"""Run window queries in fresh interpreters against an installed release wheel."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
from time import perf_counter


def plan(path, method, segment, needle):
    import binseq as bq
    import polars as pl

    reads = bq.scan_cbq(path)
    window = pl.col(f"sequence_{segment}").str.slice(8, 32)
    hit = window.str.contains(needle, literal=True)
    if method == "filter-first":
        return reads.filter(hit).select("record_id", gc=bq.gc_fraction(window))
    if method == "polars":
        features = pl.struct(gc=bq.gc_fraction(window), hit=hit)
    else:
        raise ValueError(method)
    return (
        reads.select("record_id", features.alias("features"))
        .unnest("features")
        .filter(pl.col("hit"))
        .select("record_id", "gc")
    )


def fingerprint(frame):
    import polars as pl

    if frame.schema != {"record_id": pl.UInt64, "gc": pl.Float64}:
        raise ValueError(frame.schema)
    digest = hashlib.sha256()
    for column in frame:
        if column.null_count():
            raise ValueError(f"null {column.name} in hits")
        array = column.to_arrow()
        if len(array):
            digest.update(array.buffers()[1].slice(array.offset * 8, len(array) * 8))
    return digest.hexdigest()


def worker(args):
    query = plan(args.path, args.worker, args.segment, args.needle)
    times = []
    for run in range(args.repeat + 1):
        start = perf_counter()
        output = query.collect(engine="streaming")
        elapsed = perf_counter() - start
        if not run:
            print("ready", flush=True)
            rows, digest = len(output), fingerprint(output)
        else:
            times.append(elapsed)
            if fingerprint(output) != digest:
                raise ValueError("inconsistent result across executions")
        del output
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        peak //= 1024
    print(json.dumps([rows, digest, statistics.median(times), peak]))


def benchmark(args):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "file",
            "segment",
            "needle",
            "method",
            "rows",
            "cold_ms",
            "warm_ms",
            "peak_kib",
            "sha256",
        ]
    )
    env = dict(
        os.environ,
        POLARS_MAX_THREADS=str(args.threads),
        RAYON_NUM_THREADS=str(args.threads),
    )
    expected = None
    for method in dict.fromkeys(["polars", *args.methods]):
        start = perf_counter()
        with subprocess.Popen(
            [sys.executable, *sys.argv, "--worker", method],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
        ) as child:
            ready = child.stdout.readline()
            cold = perf_counter() - start
            result = child.stdout.read()
            if child.wait() or ready.strip() != "ready":
                raise RuntimeError(f"{method} failed")
        rows, digest, warm, peak = json.loads(result)
        if expected is None:
            expected = (rows, digest)
        elif expected != (rows, digest):
            raise ValueError(f"{method} disagrees with Polars")
        writer.writerow(
            [
                args.path.name,
                args.segment,
                args.needle,
                method,
                rows,
                round(cold * 1000, 3),
                round(warm * 1000, 3),
                peak,
                digest,
            ]
        )
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--segment", type=int, default=1)
    parser.add_argument("--needle", default="ACGT")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--methods", nargs="+", default=["filter-first"])
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.threads, args.repeat, args.segment) < 1 or not args.needle:
        parser.error("use positive counts and a nonempty literal")
    if args.worker:
        worker(args)
    else:
        benchmark(args)
