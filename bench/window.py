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


def plan(path, method, segment, needle, batch_blocks, threads):
    import binseq as bq
    import polars as pl

    if method in ("reader", "reader-all", "parallel"):
        window = bq.segment(segment).slice(8, 32)
        gc, hit = window.gc_fraction(), window.contains(needle)
        if method != "reader-all":
            return bq.scan_features(
                path,
                {"gc": gc},
                where=hit,
                batch_blocks=batch_blocks,
                threads=threads if method == "parallel" else 1,
            )
        return (
            bq.scan_features(path, {"gc": gc, "hit": hit}, batch_blocks=batch_blocks)
            .filter(pl.col("hit"))
            .select("record_id", "gc")
        )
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


def fingerprint(batches):
    import polars as pl

    hashes = [hashlib.sha256(), hashlib.sha256()]
    rows = 0
    for frame in batches:
        if frame.schema != {"record_id": pl.UInt64, "gc": pl.Float64}:
            raise ValueError(frame.schema)
        rows += len(frame)
        for column, digest in zip(frame, hashes, strict=True):
            if column.null_count():
                raise ValueError(f"null {column.name} in hits")
            array = column.to_arrow()
            if len(array):
                digest.update(
                    array.buffers()[1].slice(array.offset * 8, len(array) * 8)
                )
    return rows, hashlib.sha256(b"".join(h.digest() for h in hashes)).hexdigest()


def worker(args):
    query = plan(
        args.path,
        args.worker,
        args.segment,
        args.needle,
        args.batch_blocks,
        args.threads,
    )
    times = []
    for run in range(args.repeat + 1):
        start = perf_counter()
        if args.stream:
            result = fingerprint(
                query.collect_batches(
                    engine="streaming", maintain_order=True, chunk_size=8192
                )
            )
        else:
            output = query.collect(engine="streaming")
        elapsed = perf_counter() - start
        if not run:
            print("ready", flush=True)
        if not args.stream:
            result = fingerprint([output])
            del output
        if not run:
            rows, digest = result
        else:
            times.append(elapsed)
            if result != (rows, digest):
                raise ValueError("inconsistent result across executions")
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
            "mode",
            "threads",
            "batch_blocks",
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
            assert child.stdout is not None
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
                "stream" if args.stream else "collect",
                args.threads,
                args.batch_blocks,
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
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["filter-first", "reader-all", "reader", "parallel"],
    )
    parser.add_argument("--batch-blocks", type=int, default=8)
    parser.add_argument(
        "--stream",
        action="store_true",
        help="hash ordered batches during delivery instead of collecting the result",
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        min(args.threads, args.repeat, args.segment, args.batch_blocks) < 1
        or not args.needle
    ):
        parser.error("use positive counts and a nonempty literal")
    if args.worker:
        worker(args)
    else:
        benchmark(args)
