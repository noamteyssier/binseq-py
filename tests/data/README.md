# CBQ compatibility fixtures

The paired FASTQ files came from Rust BINSEQ commit `c08e9a2` and the
v1 CBQ from `92948b8`. All three match the files under `data/` in the
pinned `17d8be7` checkout. Compare paired contents with multiplicity
because CBQ block order differs from FASTQ.

The v2 sample came from the development working tree at
`tests/data/launch-v2.cbq`. To reproduce it at `17d8be7`, use the
`two_blocks` helper in `src/cbq/read.rs` with
`ColumnarBlockWriter::with_metadata` and a single entry `sample=launch`.
Each block contains three copies of `ACTNG!` with header `read`, tag
`CB:Z:ACGT` and no quality. The resulting SHA-256 is
`ac7bda7e9abb4bd9c5222b32d161449c6b2d90814d636ee1168eea018cf7121f`.
Keep the original bytes as a compatibility fixture if encoder defaults change.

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
