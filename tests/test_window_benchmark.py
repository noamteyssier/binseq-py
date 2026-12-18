import csv
import os
from pathlib import Path
import subprocess
import sys

import binseq


def test_benchmark_checks_batch_independent_results():
    root = Path(__file__).resolve().parents[1]
    hashes = set()
    for options in ([], ["--stream"]):
        result = subprocess.check_output(
            [
                sys.executable,
                root / "bench/window.py",
                root / "tests/data/subset.cbq",
                "--repeat",
                "1",
                *options,
            ],
            text=True,
            env=dict(os.environ, PYTHONPATH=str(Path(binseq.__file__).parent.parent)),
        )
        rows = list(csv.DictReader(result.splitlines()))
        assert len(rows) == 5
        assert {row["rows"] for row in rows} == {"1594"}
        hashes.update(row["sha256"] for row in rows)
    assert len(hashes) == 1
