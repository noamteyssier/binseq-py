"""Compare warm sparse reads with a projected Polars scan on the same IDs."""

import argparse
from statistics import median
from timeit import repeat

import polars as pl
from polars.testing import assert_frame_equal

import binseq as bq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    info = bq.inspect_cbq(args.path)
    n, k = info.num_records, args.count
    if not 1 <= k <= n or args.repeat < 1:
        parser.error("require 1 <= count <= records and repeat >= 1")
    print(f"{n} records, {info.num_blocks} blocks, {k} selected")
    columns = ["record_id", "sequence_1"]
    for label, ids in [
        ("clustered", list(range((n - k) // 2, (n - k) // 2 + k))),
        ("scattered", [i * n // k for i in range(k)]),
    ]:

        def fetch():
            return bq.fetch_cbq(args.path, ids, columns=columns)

        def scan():
            return (
                bq.scan_cbq(args.path)
                .select(columns)
                .filter(pl.col("record_id").is_in(ids))
                .collect()
            )

        assert_frame_equal(fetch(), scan())
        for func in [fetch, scan]:
            seconds = median(repeat(func, number=1, repeat=args.repeat))
            print(f"{label} {func.__name__}: {seconds * 1000:.3f} ms")


if __name__ == "__main__":
    main()
