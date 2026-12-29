"""Streamed chat chunks are read with the SDK's JSON decoder, sync and async.

A citation chunk carries file metadata written by whoever uploaded the file,
so its keys and values are untrusted. These tests pin what the reader returns
for such a chunk and what it raises for a line that is not JSON.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone.async_client.assistants import AsyncAssistants
from pinecone.client.assistants import Assistants
from pinecone.models.assistant.streaming import (
    ChatCompletionStreamChunk,
    StreamCitationChunk,
    StreamContentChunk,
)
from tests.factories import make_assistant_file_response, make_assistant_response
from tests.unit.json_reference import reference_dumps

BASE_URL = "https://api.test.pinecone.io"
DATA_PLANE_URL = "https://test-assistant-abc123.svc.pinecone.io/assistant"

_METADATA: dict[str, Any] = {
    "author": "Zoë 😀",
    "a" * 32: "long key",
    "aa": 1,
    "count": 18446744073709551615,
    "wide": 18446744073709551616,
    "tags": ["x", 1, 2.5, None, True],
    "nested": {"deep": [[{"k": "v"}]]},
}

_CITATION = {
    "type": "citation",
    "id": "cit1",
    "citation": {
        "position": 5,
        "references": [{"file": make_assistant_file_response(metadata=_METADATA), "pages": [1, 2]}],
    },
}

_SSE = (
    b"data: "
    + reference_dumps({"type": "content_chunk", "id": "c1", "delta": {"content": "Hé"}})
    + b"\ndata: "
    + reference_dumps(_CITATION)
    + b"\n"
)

_COMPLETION_SSE = (
    b"data: "
    + reference_dumps(
        {
            "id": "c1",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hé"}}],
            "model": "gpt-4o",
        }
    )
    + b"\n"
)


def _mock_routes(path: str, body: bytes) -> None:
    respx.get(f"{BASE_URL}/assistant/assistants/test-assistant").mock(
        return_value=httpx.Response(200, json=make_assistant_response()),
    )
    respx.post(f"{DATA_PLANE_URL}/{path}").mock(return_value=httpx.Response(200, content=body))


def _check_chunks(chunks: list[Any]) -> None:
    assert isinstance(chunks[0], StreamContentChunk)
    assert chunks[0].delta.content == "Hé"
    assert isinstance(chunks[1], StreamCitationChunk)
    metadata = chunks[1].citation.references[0].file.metadata
    assert metadata == _METADATA
    assert type(metadata["count"]) is int
    assert type(metadata["wide"]) is int


@pytest.fixture
def assistants() -> Assistants:
    return Assistants(config=PineconeConfig(api_key="test-key", host=BASE_URL))


@pytest.fixture
def async_assistants() -> AsyncAssistants:
    return AsyncAssistants(config=PineconeConfig(api_key="test-key", host=BASE_URL))


@respx.mock
def test_sync_chat_stream_reads_untrusted_citation_metadata(assistants: Assistants) -> None:
    _mock_routes("chat/test-assistant", _SSE)
    chunks = list(
        assistants.chat(assistant_name="test-assistant", messages=[{"content": "q"}], stream=True)
    )
    _check_chunks(chunks)


@respx.mock
async def test_async_chat_stream_reads_untrusted_citation_metadata(
    async_assistants: AsyncAssistants,
) -> None:
    _mock_routes("chat/test-assistant", _SSE)
    stream = await async_assistants.chat(
        assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
    )
    _check_chunks([chunk async for chunk in stream])  # type: ignore[union-attr]


@respx.mock
def test_sync_chat_completions_stream_reads_chunks(assistants: Assistants) -> None:
    _mock_routes("chat/test-assistant/chat/completions", _COMPLETION_SSE)
    chunks = list(
        assistants.chat_completions(
            assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
        )
    )
    assert isinstance(chunks[0], ChatCompletionStreamChunk)
    assert chunks[0].choices[0].delta.content == "Hé"


@respx.mock
async def test_async_chat_completions_stream_reads_chunks(
    async_assistants: AsyncAssistants,
) -> None:
    _mock_routes("chat/test-assistant/chat/completions", _COMPLETION_SSE)
    stream = await async_assistants.chat_completions(
        assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
    )
    chunks = [chunk async for chunk in stream]  # type: ignore[union-attr]
    assert isinstance(chunks[0], ChatCompletionStreamChunk)
    assert chunks[0].choices[0].delta.content == "Hé"


@pytest.mark.parametrize("line", [b"data: {not json}\n", b"data: [1,]\n", b"data: NaN\n"])
@respx.mock
def test_sync_chat_stream_raises_json_decode_error_on_a_malformed_line(
    assistants: Assistants, line: bytes
) -> None:
    _mock_routes("chat/test-assistant", line)
    with pytest.raises(json.JSONDecodeError):
        list(
            assistants.chat(
                assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
            )
        )


@pytest.mark.parametrize("line", [b"data: {not json}\n", b"data: [1,]\n", b"data: NaN\n"])
@respx.mock
async def test_async_chat_stream_raises_json_decode_error_on_a_malformed_line(
    async_assistants: AsyncAssistants, line: bytes
) -> None:
    _mock_routes("chat/test-assistant", line)
    stream = await async_assistants.chat(
        assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
    )
    with pytest.raises(json.JSONDecodeError):
        [chunk async for chunk in stream]  # type: ignore[union-attr]


def _sse_with_percent_done_too_large_for_a_float() -> bytes:
    file = make_assistant_file_response(percent_done=10**400)
    citation = {"position": 5, "references": [{"file": file, "pages": [1]}]}
    chunk = {"type": "citation", "id": "cit1", "citation": citation}
    return b"data: " + json.dumps(chunk).encode() + b"\n" + _SSE


@respx.mock
def test_sync_chat_stream_skips_a_chunk_with_a_number_too_large_for_its_field(
    assistants: Assistants,
) -> None:
    _mock_routes("chat/test-assistant", _sse_with_percent_done_too_large_for_a_float())
    chunks = list(
        assistants.chat(assistant_name="test-assistant", messages=[{"content": "q"}], stream=True)
    )
    _check_chunks(chunks)


@respx.mock
async def test_async_chat_stream_skips_a_chunk_with_a_number_too_large_for_its_field(
    async_assistants: AsyncAssistants,
) -> None:
    _mock_routes("chat/test-assistant", _sse_with_percent_done_too_large_for_a_float())
    stream = await async_assistants.chat(
        assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
    )
    _check_chunks([chunk async for chunk in stream])  # type: ignore[union-attr]
