"""Map reads to a reference genome with minibwa.

Needs the optional extension, installed with `binseq[minibwa]`.

```python
import binseq as bq
import polars as pl
from binseq.minibwa import Index

index = Index.build("genome.fa")  # or Index("genome.fa") once it is built
hits = (
    bq.scan_cbq("reads.cbq")
    .select("record_id", index.map("sequence_1", "sequence_2"))
    .unnest("alignment")
    .filter(pl.col("mapq_1") >= 30)
)
```
"""

from functools import partial
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import polars as pl
import pyarrow as pa

from ._expr import _integer
from ._grep import _buffers
from ._native import thread_pool_size

try:
    import binseq_minibwa as _native
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "binseq.minibwa needs an optional extension: install binseq[minibwa]",
        name=error.name,
    ) from error

__all__ = ["Index"]

_BUILD = """\
import sys, pathlib, binseq_minibwa
fasta, prefix, threads = sys.argv[1:]
binseq_minibwa.build(pathlib.Path(fasta), pathlib.Path(prefix), int(threads))
"""


def _files(prefix: Path) -> list[Path]:
    return [Path(f"{prefix}{suffix}") for suffix in (".l2b", ".mbw")]


def _map(series, *, index, insert_size):
    rows = len(series[0])
    segments, proper = index._native.map(_buffers(series), rows, insert_size)

    def column(dtype, valid, *buffers):
        parts = [None if valid is None else pa.py_buffer(valid)]
        parts.extend(pa.py_buffer(data) for data in buffers)
        return pl.Series(pa.Array.from_buffers(dtype, rows, parts))

    fields = {}
    for i, segment in enumerate(segments, 1):
        valid, ref, pos, end, reverse, mapq, offsets, cigar = segment
        fields[f"ref_{i}"] = column(pa.uint32(), valid, ref).cat.to(index._contigs)
        fields[f"pos_{i}"] = column(pa.int64(), valid, pos)
        fields[f"end_{i}"] = column(pa.int64(), valid, end)
        fields[f"reverse_{i}"] = column(pa.bool_(), valid, reverse)
        fields[f"mapq_{i}"] = column(pa.uint8(), valid, mapq)
        fields[f"cigar_{i}"] = column(pa.large_string(), valid, offsets, cigar)
    if len(segments) == 2:
        fields["proper_pair"] = column(pa.bool_(), None, proper)
    return pl.DataFrame(fields).to_struct("alignment")


class Index:
    """A minibwa index of a reference genome.

    The index files are memory-mapped, so processes on one machine share
    them. Keep the files unchanged while the index is in use.

    Args:
        prefix: Path of the index files without `.l2b` and `.mbw`, as given
            to `Index.build` or `minibwa index`.

    Raises:
        FileNotFoundError: An index file is missing.
        OSError: The files are truncated, not a minibwa index, or from
            different or empty references.

    Example:
        >>> index = Index("genome.fa")  # doctest: +SKIP
    """

    def __init__(self, prefix: str | Path):
        self.prefix = Path(prefix).absolute()
        for path in _files(self.prefix):
            path.open("rb").close()
        self._native = _native.Index(self.prefix, thread_pool_size())
        self._contigs = pl.Enum(self._native.contigs())

    def __reduce__(self):
        return type(self), (self.prefix,)

    def __repr__(self):
        return f"Index({str(self.prefix)!r})"

    @property
    def contigs(self) -> list[str]:
        """Contig names in reference order."""
        return self._contigs.categories.to_list()

    @classmethod
    def build(
        cls,
        fasta: str | Path,
        prefix: str | Path | None = None,
        *,
        overwrite: bool = False,
    ) -> "Index":
        """Index a FASTA file and load the result.

        Writes `<prefix>.l2b` and `<prefix>.mbw`, which `minibwa map` can
        also read. Human chromosome 1 took 11 seconds and 2.6 GB of memory
        with 8 threads.

        Args:
            fasta: Reference FASTA file, optionally gzipped.
            prefix: Path of the index files without suffixes. Defaults to
                the FASTA path.
            overwrite: Replace existing index files.

        Returns:
            The loaded index.

        Raises:
            FileNotFoundError: The FASTA file is missing.
            FileExistsError: An index file exists and `overwrite` is false.
            OSError: The index files cannot be written.
            RuntimeError: minibwa could not index the FASTA file, for
                example because it has no sequence.
        """
        fasta = Path(fasta).absolute()
        prefix = fasta if prefix is None else Path(prefix).absolute()
        fasta.open("rb").close()
        for path in _files(prefix):
            if path.exists() and not overwrite:
                raise FileExistsError(
                    f"{path} exists. Pass overwrite=True to replace it"
                )
        # A running scan can still map the old files, so replace them only when done.
        with TemporaryDirectory(dir=prefix.parent, prefix=".minibwa-") as directory:
            built = Path(directory, "index")
            threads = str(thread_pool_size())
            # minibwa aborts its process on errors such as an unreadable FASTA.
            child = subprocess.run(
                [sys.executable, "-c", _BUILD, fasta, built, threads],
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                child.check_returncode()
                cls(built)
            except (subprocess.CalledProcessError, OSError) as error:
                raise RuntimeError(
                    f"minibwa could not index {fasta}:\n{child.stderr}"
                ) from error
            for source, path in zip(_files(built), _files(prefix)):
                source.replace(path)
        return cls(prefix)

    def map(
        self,
        read1: str | pl.Expr,
        read2: str | pl.Expr | None = None,
        *,
        insert_size: tuple[int, int] = (400, 100),
    ) -> pl.Expr:
        """Map each read, or read pair, to its primary alignment.

        Records are mapped in parallel and independently, so filters and
        limits on the rows never change an alignment. minibwa picks one of
        several equally good locations by read name. Here a hash of the
        record's sequences takes the place of the name, so identical records
        share a location.

        Args:
            read1: A column name or String expression.
            read2: The mates. Reads are paired by row.
            insert_size: Mean and standard deviation of the fragment length.
                A proper pair lies within 4 standard deviations. Unlike the
                minibwa command line, it is not estimated from the reads.

        Returns:
            A Struct expression named `alignment`. Each read `N` has the
            fields below, null if it is unmapped, null or empty. Pairs also
            have a Boolean `proper_pair`.

            - `ref_N`: contig name, an Enum in reference order.
            - `pos_N`, `end_N`: zero-based, half-open reference interval.
            - `reverse_N`: whether the read maps to the reverse strand.
            - `mapq_N`: mapping quality.
            - `cigar_N`: CIGAR string in reference orientation, including
              soft clips.

        Example:
            >>> hits = reads.select(index.map("sequence_1"))  # doctest: +SKIP
        """
        mean, sd = insert_size
        _integer("insert size mean", mean, 1, 2**31 - 1)
        _integer("insert size standard deviation", sd, 1, 2**31 - 1)
        reads = [read1] if read2 is None else [read1, read2]
        fields: dict[str, pl.DataType | type[pl.DataType]] = {}
        for i in range(1, len(reads) + 1):
            fields[f"ref_{i}"] = self._contigs
            fields[f"pos_{i}"] = fields[f"end_{i}"] = pl.Int64
            fields[f"reverse_{i}"] = pl.Boolean
            fields[f"mapq_{i}"] = pl.UInt8
            fields[f"cigar_{i}"] = pl.String
        if read2 is not None:
            fields["proper_pair"] = pl.Boolean
        return pl.map_batches(
            reads,
            partial(_map, index=self, insert_size=(mean, sd)),
            return_dtype=pl.Struct(fields),
            is_elementwise=True,
        ).alias("alignment")
