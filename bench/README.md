# Local CBQ benchmark

Install the release wheel in a virtual environment. From the repository
root run `BQTOOLS=../bqtools/target/release/bqtools python bench/run.py`
on Linux with GNU time. The executable needs fuzzy search enabled.

[Raw measurements](results.csv) use 1, 8 and 32 copies of the paired
24,893-record subset, re-encoded by bqtools cat. Each task runs once in
a fresh process. Wall time includes startup and imports. Peak RSS is
reported in KiB and throughput counts input records per second.
These short runs are illustrative and sensitive to startup and caching.

| Input records | Full collect peak MiB | Filter and sink peak MiB |
| ---: | ---: | ---: |
| 24,893 | 170 | 196 |
| 199,144 | 267 | 200 |
| 796,576 | 612 | 190 |

The sink kept 780,640 of 796,576 records matching CGGT on either mate,
using ordered batches of 8,192 rows. The full scan materialized the
entire table. The length task sums length_2. The exact and fuzzy tasks
count CGGTATTG on either mate, with one edit for fuzzy. Python and
bqtools agreed on 512 exact and 12,256 fuzzy matches at the largest size.
Only those two tasks have matching CLI comparisons.

Measured on Linux x86-64, AMD Ryzen 7 7700X, four Polars, Rayon and
bqtools threads. CPython 3.13.11, Polars 2.2.0, PyArrow 26.0.1,
binseq-py f0cb2b4, Rust 1.100.1 targeting generic x86-64, BINSEQ
17d8be7, bqtools 0.7.0 from the local b0c82f8 checkout.
