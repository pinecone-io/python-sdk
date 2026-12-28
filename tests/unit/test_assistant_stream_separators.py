"""A streamed answer or citation may hold a raw U+2028, U+2029 or U+0085."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone.models.assistant.streaming import (
    AsyncChatCompletionStream,
    AsyncChatStream,
    ChatCompletionStream,
    ChatStream,
)

HOST = "https://assistant.test"
SEPARATORS = pytest.mark.parametrize(
    "sep", ["\u2028", "\u2029", "\u0085"], ids=["U+2028", "U+2029", "U+0085"]
)
LINE_ENDINGS = pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"], ids=["LF", "CRLF", "CR"])
MESSAGES = [{"role": "user", "content": "q"}]

Read = Callable[[list[bytes]], Awaitable[list[Any]]]


def _mock(chunks: list[bytes], *, is_async: bool) -> None:
    async def _async_body() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    respx.get(f"{HOST}/assistant/assistants/docs").mock(
        return_value=httpx.Response(200, json={"name": "docs", "status": "Ready", "host": HOST})
    )
    respx.post(url__startswith=f"{HOST}/assistant/chat/docs").mock(
        side_effect=lambda _request: httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_async_body() if is_async else iter(chunks),
        )
    )


@pytest.fixture
def sync_client() -> Iterator[Pinecone]:
    with respx.mock, Pinecone(api_key="k", host=HOST) as pc:
        yield pc


@pytest.fixture
async def async_client() -> AsyncIterator[AsyncPinecone]:
    with respx.mock:
        async with AsyncPinecone(api_key="k", host=HOST) as pc:
            yield pc


@pytest.fixture(params=["sync", "async"])
def read_chat(
    request: pytest.FixtureRequest, sync_client: Pinecone, async_client: AsyncPinecone
) -> Read:
    async def _sync(chunks: list[bytes]) -> list[Any]:
        _mock(chunks, is_async=False)
        stream = sync_client.assistants.chat(assistant_name="docs", messages=MESSAGES, stream=True)
        assert isinstance(stream, ChatStream)
        return list(stream)

    async def _async(chunks: list[bytes]) -> list[Any]:
        _mock(chunks, is_async=True)
        stream = await async_client.assistants.chat(
            assistant_name="docs", messages=MESSAGES, stream=True
        )
        assert isinstance(stream, AsyncChatStream)
        return [chunk async for chunk in stream]

    return _sync if request.param == "sync" else _async


@pytest.fixture(params=["sync", "async"])
def read_completions(
    request: pytest.FixtureRequest, sync_client: Pinecone, async_client: AsyncPinecone
) -> Read:
    async def _sync(chunks: list[bytes]) -> list[Any]:
        _mock(chunks, is_async=False)
        stream = sync_client.assistants.chat_completions(
            assistant_name="docs", messages=MESSAGES, stream=True
        )
        assert isinstance(stream, ChatCompletionStream)
        return list(stream)

    async def _async(chunks: list[bytes]) -> list[Any]:
        _mock(chunks, is_async=True)
        stream = await async_client.assistants.chat_completions(
            assistant_name="docs", messages=MESSAGES, stream=True
        )
        assert isinstance(stream, AsyncChatCompletionStream)
        return [chunk async for chunk in stream]

    return _sync if request.param == "sync" else _async


def _body(events: list[dict[str, Any]], eol: str = "\n") -> bytes:
    return "".join(
        f"data: {json.dumps(event, ensure_ascii=False)}{eol}{eol}" for event in events
    ).encode()


def _chat_body(text: str, eol: str = "\n") -> bytes:
    common = {"id": "i", "model": "gpt-4.1-mini"}
    reference = {
        "file": {"id": "f", "name": "a.txt", "status": "Available", "metadata": {"note": text}},
        "pages": [1],
        "highlight": {"type": "text", "content": text},
    }
    return _body(
        [
            {"type": "content_chunk", **common, "delta": {"content": text}},
            {"type": "citation", **common, "citation": {"position": 1, "references": [reference]}},
            {"type": "message_end", **common, "finish_reason": "stop"},
        ],
        eol,
    )


def _completions_body(text: str, eol: str = "\n") -> bytes:
    common = {"id": "i", "model": "gpt-4.1-mini"}
    return _body(
        [
            {**common, "choices": [{"index": 0, "delta": {"content": text}}]},
            {**common, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ],
        eol,
    )


def _check_chat(chunks: list[Any], text: str) -> None:
    content, citation, end = chunks
    assert content.delta.content == text
    (reference,) = citation.citation.references
    assert reference.highlight.content == text
    assert reference.file.metadata == {"note": text}
    assert end.finish_reason == "stop"


def _check_completions(chunks: list[Any], text: str) -> None:
    content, end = chunks
    assert content.choices[0].delta.content == text
    assert end.choices[0].finish_reason == "stop"


@SEPARATORS
@LINE_ENDINGS
async def test_chat_keeps_separators_in_answers_and_citations(
    read_chat: Read, sep: str, eol: str
) -> None:
    text = f"A{sep}B"
    _check_chat(await read_chat([_chat_body(text, eol)]), text)


@SEPARATORS
@LINE_ENDINGS
async def test_chat_completions_keeps_separators(
    read_completions: Read, sep: str, eol: str
) -> None:
    text = f"A{sep}B"
    _check_completions(await read_completions([_completions_body(text, eol)]), text)


@LINE_ENDINGS
async def test_chat_split_at_every_byte(read_chat: Read, eol: str) -> None:
    text = "A\u2028é😀B"
    body = _chat_body(text, eol)
    for cut in range(1, len(body)):
        _check_chat(await read_chat([body[:cut], body[cut:]]), text)
    _check_chat(await read_chat([body[i : i + 1] for i in range(len(body))]), text)


@LINE_ENDINGS
async def test_chat_completions_split_at_every_byte(read_completions: Read, eol: str) -> None:
    text = "A\u2028é😀B"
    body = _completions_body(text, eol)
    for cut in range(1, len(body)):
        _check_completions(await read_completions([body[:cut], body[cut:]]), text)
    _check_completions(await read_completions([body[i : i + 1] for i in range(len(body))]), text)
