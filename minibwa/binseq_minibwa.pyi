from pathlib import Path

_Segment = tuple[bytes, bytes, bytes, bytes, bytes, bytes, bytes, bytes]

class Index:
    def __init__(self, prefix: Path, threads: int) -> None: ...
    def contigs(self) -> list[str]: ...
    def map(
        self,
        columns: list[tuple[bytes, bytes]],
        rows: int,
        insert_size: tuple[int, int],
    ) -> tuple[list[_Segment], bytes]: ...

def build(fasta: Path, prefix: Path, threads: int) -> None: ...
