# CBQ compatibility fixtures

These files come from the local BINSEQ development checkout at 17d8be7.
The v1 paired sample and reference FASTQ files are from `data/`. Compare
paired contents with multiplicity because CBQ block order differs from FASTQ.
The v2 sample comes from the working tree at `tests/data/launch-v2.cbq`.
It covers two blocks with tags, headers and non-ACGT bytes.

## Reference counts

Run with a fuzzy-enabled bqtools 0.7.0 build (checkout b0c82f8).
Each row gives the arguments after `bqtools grep -C tests/data/subset.cbq`.

| Arguments | Records |
| --- | ---: |
| `CGGT ACGC` | 24197 |
| `--or-logic CGGT ACGC` | 24425 |
| `--rc CGGTATTG` | 7 |
| `'^CGG[TA]'` | 105 |
| `-z -k 0 CGGTATTN` | 38 |
| `-z -k 1 CGGTATTG` | 383 |
| `-z -k 1 -i CGGTATTG` | 367 |
| `-z -k 1 --max-n-frac 0 CGGTATTG` | 383 |
| `-z -k 1 CGGTATTG ACGCGGTT` | 376 |
| `-z -k 1 -e 1:CGGTATTG -e 2:ACGCGGTT` | 283 |

`invalid-utf8.cbq` has three one-segment records, `ACGT`, `AC\xffT` and `GGCC`,
written with the BINSEQ Rust writer (the Python writer rejects non-ASCII).
