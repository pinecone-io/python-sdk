"""Line splitting for server-sent event streams, in the sync and the async form."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Iterator

import pytest

from pinecone._internal.sse_lines import aiter_sse_lines, iter_sse_lines


async def _as_async(chunks: Iterable[bytes]) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


async def _split(chunks: list[bytes]) -> list[str]:
    lines = list(iter_sse_lines(chunks))
    assert [line async for line in aiter_sse_lines(_as_async(chunks))] == lines
    return lines


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        pytest.param([], [], id="empty-stream"),
        pytest.param([b"a\nb\r\nc\rd\n"], ["a", "b", "c", "d"], id="each-line-ending"),
        pytest.param([b"a\n\nb\r\n\r\nc\r\rd"], ["a", "", "b", "", "c", "", "d"], id="blank-lines"),
        pytest.param([b"a\r", b"\nb\n"], ["a", "b"], id="crlf-across-chunks"),
        pytest.param([b"a\r", b"", b"\nb\n"], ["a", "b"], id="crlf-around-an-empty-chunk"),
        pytest.param([b"a\r", b"\n", b"\nb\n"], ["a", "", "b"], id="crlf-then-lf"),
        pytest.param([b"a\r", b"\r", b"b\n"], ["a", "", "b"], id="cr-then-cr"),
        pytest.param([b"a\r", b"b\n"], ["a", "b"], id="cr-at-the-end-of-a-chunk"),
        pytest.param([b"a\r"], ["a"], id="cr-at-the-end-of-the-stream"),
        pytest.param([b"a\nb", b"c"], ["a", "bc"], id="last-line-without-an-ending"),
        pytest.param([b"\xe2", b"\x80", b"\xa8\n"], ["\u2028"], id="character-across-chunks"),
        pytest.param(
            [b"a\xffb\n\xe2\x80\nc\xe2"], ["a\ufffdb", "\ufffd", "c\ufffd"], id="bad-utf-8"
        ),
    ],
)
async def test_lines(chunks: list[bytes], expected: list[str]) -> None:
    assert await _split(chunks) == expected


@pytest.mark.parametrize(
    "char", list("\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"), ids=lambda c: f"U+{ord(c):04X}"
)
async def test_other_line_separators_stay_in_the_line(char: str) -> None:
    assert await _split([f"a{char}b\n".encode()]) == [f"a{char}b"]


async def test_a_cr_ends_its_line_before_the_next_chunk_arrives() -> None:
    taken: list[bytes] = []

    def _chunks() -> Iterator[bytes]:
        for chunk in (b"data: 1\r\r", b"\ndata: 2\r"):
            taken.append(chunk)
            yield chunk

    lines = iter_sse_lines(_chunks())
    assert [next(lines), next(lines)] == ["data: 1", ""]
    assert len(taken) == 1
    assert list(lines) == ["data: 2"]

    taken.clear()
    async_lines = aiter_sse_lines(_as_async(_chunks()))
    assert [await async_lines.__anext__(), await async_lines.__anext__()] == ["data: 1", ""]
    assert len(taken) == 1
    assert [line async for line in async_lines] == ["data: 2"]
