"""Exact Tree-sitter-style coordinates without native Point objects."""
from __future__ import annotations

from bisect import bisect_right


class ByteCoordinates:
    """Index LF-delimited UTF-8 bytes once; rows and columns are zero-based."""

    def __init__(self, source: bytes) -> None:
        self._size = len(source)
        self._line_starts = [0, *(index + 1 for index, byte in enumerate(source) if byte == 10)]

    def point(self, byte_offset: int) -> tuple[int, int]:
        if type(byte_offset) is not int or not 0 <= byte_offset <= self._size:
            raise ValueError("invalid_source_byte_offset")
        row = bisect_right(self._line_starts, byte_offset) - 1
        return row, byte_offset - self._line_starts[row]
