"""Type stubs for the PyO3 extension. Keep in sync with src/."""

from collections.abc import Iterable, Sequence
from os import PathLike
from typing import Any

from ._write import Layout

_Path = str | PathLike[str]
# (validity, offsets, data)
_Buffers = tuple[bytes | None, bytes | None, bytes]
# (key, kind)
_Tags = list[tuple[str, str]]
# (segment, offset, length, literal)
_Spec = tuple[int, int, int | None, str | None]
# (rows, record_ids, columns)
_Output = tuple[int, bytes, list[tuple[bytes | None, bytes]]]

class Scan:
    def __init__(self, path: _Path, tags: _Tags | None = None) -> None: ...
    def schema(self) -> list[tuple[str, str]]: ...
    def project(self, names: list[str]) -> None: ...
    def next_batch(
        self, limit: int | None = None
    ) -> tuple[int, list[_Buffers]] | None: ...

class FilteredScan:
    def __init__(
        self,
        path: _Path,
        inputs: list[str],
        names: list[str],
        patterns: list[tuple[str, str]],
        tags: _Tags | None,
    ) -> None: ...
    def next_batches(self) -> list[tuple[int, list[_Buffers]]]: ...
    def gather(self, ids: list[int]) -> list[_Buffers]: ...

class FeatureScan:
    def __init__(
        self, path: _Path, specs: list[_Spec], predicate: _Spec | None, ids: bool
    ) -> None: ...
    def next_batch(self, blocks: int, limit: int | None = None) -> _Output | None: ...

class OrderedScan:
    def __init__(
        self,
        path: _Path,
        specs: list[_Spec],
        predicate: _Spec | None,
        ids: bool,
        threads: int,
    ) -> None: ...
    def next_batches(self, blocks: int) -> list[_Output] | None: ...

class Matcher:
    def __init__(
        self,
        patterns: Iterable[str],
        mode: str,
        edits: int,
        inexact: bool,
        max_n_frac: float | None,
    ) -> None: ...
    def match_ids(
        self, columns: list[tuple[bytes, bytes]], rows: int
    ) -> tuple[bytes, bytes]: ...
    def evaluate(
        self, columns: list[tuple[bytes, bytes]], rows: int, any: bool
    ) -> bytes: ...

def infer_tags(paths: Sequence[_Path], limit: int | None) -> _Tags: ...
def inspect(path: _Path) -> dict[str, Any]: ...
def fetch(
    path: _Path, ids: list[int], names: list[str] | None, tags: _Tags | None
) -> tuple[list[tuple[str, str]], list[_Buffers], int, list[int] | None]: ...
def write(
    path: _Path,
    layout: Layout,
    metadata: list[tuple[str, str]],
    overwrite: bool,
    batches: Iterable[tuple[int, dict[str, tuple[bytes | None, bytes, bytes]]]],
) -> None: ...
def encode_cbq(
    inputs: Sequence[Sequence[_Path]],
    path: _Path,
    segments: int,
    headers: bool,
    qualities: bool,
    metadata: list[tuple[str, str]],
    threads: int,
    ordered: bool,
    overwrite: bool,
) -> None: ...
def reverse_complement(offsets: bytes, data: bytes) -> bytes: ...

class BaseComposition:
    def __init__(self) -> None: ...
    def push(self, offsets: bytes, data: bytes) -> None: ...
    def counts(self) -> list[list[int]]: ...

def thread_pool_size() -> int: ...
