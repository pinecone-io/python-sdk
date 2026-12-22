"""``except PineconeError`` catches a JSON failure, and so does the builtin type."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from pinecone import Admin, AsyncPinecone, Pinecone, PineconeError
from pinecone._internal.config import PineconeConfig
from pinecone._internal.json_codec import JSONDecodeError
from pinecone.async_client.assistants import AsyncAssistants
from pinecone.client.assistants import Assistants
from tests.factories import make_assistant_response

BASE_URL = "https://api.test.pinecone.io"
DATA_PLANE_URL = "https://test-assistant-abc123.svc.pinecone.io/assistant"

STREAMS = [
    ("chat", "chat/test-assistant"),
    ("chat_completions", "chat/test-assistant/chat/completions"),
]
OVERSIZED_SCHEMA: dict[str, Any] = {
    "fields": {"your_vector": {"type": "dense_vector", "dimension": 2**70, "metric": "cosine"}}
}

catches_decode_error = pytest.mark.parametrize("caught", [PineconeError, json.JSONDecodeError])
catches_encode_error = pytest.mark.parametrize("caught", [PineconeError, TypeError])


def _mock_malformed_stream(path: str) -> None:
    respx.get(f"{BASE_URL}/assistant/assistants/test-assistant").mock(
        return_value=httpx.Response(200, json=make_assistant_response()),
    )
    respx.post(f"{DATA_PLANE_URL}/{path}").mock(
        return_value=httpx.Response(200, content=b"data: {not json}\n")
    )


@catches_decode_error
@pytest.mark.parametrize(("method", "path"), STREAMS)
@respx.mock
def test_malformed_stream_line(method: str, path: str, caught: type[Exception]) -> None:
    _mock_malformed_stream(path)
    assistants = Assistants(config=PineconeConfig(api_key="test-key", host=BASE_URL))
    stream = getattr(assistants, method)(
        assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
    )
    with pytest.raises(caught):
        list(stream)


@catches_decode_error
@pytest.mark.parametrize(("method", "path"), STREAMS)
@respx.mock
async def test_malformed_stream_line_async(method: str, path: str, caught: type[Exception]) -> None:
    _mock_malformed_stream(path)
    assistants = AsyncAssistants(config=PineconeConfig(api_key="test-key", host=BASE_URL))
    stream = await getattr(assistants, method)(
        assistant_name="test-assistant", messages=[{"content": "q"}], stream=True
    )
    with pytest.raises(caught):
        [chunk async for chunk in stream]


@catches_encode_error
@respx.mock
def test_create_index_with_an_oversized_integer(caught: type[Exception]) -> None:
    with Pinecone(api_key="test-key") as pc, pytest.raises(caught):
        pc.indexes.create(name="movie-recommendations", schema=OVERSIZED_SCHEMA)


@catches_encode_error
@respx.mock
async def test_create_index_with_an_oversized_integer_async(caught: type[Exception]) -> None:
    async with AsyncPinecone(api_key="test-key") as pc:
        with pytest.raises(caught):
            await pc.indexes.create(name="movie-recommendations", schema=OVERSIZED_SCHEMA)


@catches_encode_error
@respx.mock
def test_admin_login_with_a_client_id_that_is_not_utf8(caught: type[Exception]) -> None:
    with pytest.raises(caught):
        Admin(client_id="\ud800", client_secret="secret")


def test_decode_error_reads_like_the_standard_one() -> None:
    args = ("Expecting value", '{\n"matches": }', 13)
    error = JSONDecodeError(*args)
    standard = json.JSONDecodeError(*args)

    assert str(error) == error.message == str(standard)
    assert error.cause is None
    for name in ("msg", "doc", "pos", "lineno", "colno"):
        assert getattr(error, name) == getattr(standard, name)
