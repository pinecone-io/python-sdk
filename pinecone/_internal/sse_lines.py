"""Splitting a server-sent event stream into lines.

The format ends a line only at LF, CRLF or CR. ``str.splitlines``, and httpx's
``iter_lines`` with it, also splits at characters such as U+2028, U+2029 and U+0085,
which JSON allows unescaped inside a string.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator

_LINE_END = re.compile(rb"\r\n|\r|\n")


class _LineSplitter:
    """Collects bytes and returns each line, decoded as UTF-8, once its end arrives.

    A CR ends its line at once, because the next chunk may be a long time coming. If
    that chunk starts with LF, the LF is the rest of a CRLF and is dropped.
    """

    def __init__(self) -> None:
        self._partial = bytearray()
        self._ended_with_cr = False

    def feed(self, chunk: bytes) -> list[str]:
        if not chunk:
            return []
        if self._ended_with_cr:
            chunk = chunk.removeprefix(b"\n")
        self._ended_with_cr = chunk.endswith(b"\r")
        first, *rest = _LINE_END.split(chunk)
        self._partial += first
        if not rest:
            return []
        *complete, unfinished = rest
        lines = [self._partial, *complete]
        self._partial = bytearray(unfinished)
        return [line.decode("utf-8", errors="replace") for line in lines]

    def flush(self) -> list[str]:
        return [self._partial.decode("utf-8", errors="replace")] if self._partial else []


def iter_sse_lines(chunks: Iterable[bytes]) -> Iterator[str]:
    """Yield the lines of a stream, without their endings, as each one completes."""
    splitter = _LineSplitter()
    for chunk in chunks:
        yield from splitter.feed(chunk)
    yield from splitter.flush()


async def aiter_sse_lines(chunks: AsyncIterable[bytes]) -> AsyncIterator[str]:
    """Async twin of :func:`iter_sse_lines`."""
    splitter = _LineSplitter()
    async for chunk in chunks:
        for line in splitter.feed(chunk):
            yield line
    for line in splitter.flush():
        yield line
