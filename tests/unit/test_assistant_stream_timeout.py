"""Streaming chat and chat completions check the caller's own per-call ``timeout=``.

A bad per-call ``timeout=`` is refused before anything is sent, with the same
rule as every other REST call.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError
from tests.factories import make_assistant_response

BASE_URL = "https://api.test.pinecone.io"
DATA_PLANE_URL = "https://test-assistant-abc123.svc.pinecone.io/assistant"
SSE_BODY = (
    b'data: {"type": "message_start", "model": "gpt-4o", "role": "assistant"}\n'
    b'data: {"type": "message_end", "id": "end1",'
    b' "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}}\n'
)
BAD_TIMEOUTS: list[tuple[Any, type[Exception]]] = [
    ("5", PineconeTypeError),
    (0, PineconeValueError),
    (False, PineconeValueError),
    (-1, PineconeValueError),
    (float("nan"), PineconeValueError),
]
METHODS = ["chat", "chat_completions"]


def _mock_routes(router: respx.MockRouter) -> list[respx.Route]:
    router.get(f"{BASE_URL}/assistant/assistants/test-assistant").mock(
        return_value=httpx.Response(200, json=make_assistant_response())
    )
    return [
        router.post(f"{DATA_PLANE_URL}/chat/test-assistant{suffix}").mock(
            return_value=httpx.Response(200, content=SSE_BODY)
        )
        for suffix in ("", "/chat/completions")
    ]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("value", "error"), BAD_TIMEOUTS, ids=repr)
def test_sync_bad_per_call_timeout_refused(method: str, value: Any, error: type[Exception]) -> None:
    pc = Pinecone(api_key="test-key", host=BASE_URL)
    with respx.mock(assert_all_called=False) as router:
        routes = _mock_routes(router)
        with pytest.raises(error, match=r"^timeout must be"):
            list(
                getattr(pc.assistants, method)(
                    assistant_name="test-assistant",
                    messages=[{"content": "Hi"}],
                    stream=True,
                    timeout=value,
                )
            )
    assert all(len(route.calls) == 0 for route in routes)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("value", "error"), BAD_TIMEOUTS, ids=repr)
async def test_async_bad_per_call_timeout_refused(
    method: str, value: Any, error: type[Exception]
) -> None:
    async with AsyncPinecone(api_key="test-key", host=BASE_URL) as pc:
        with respx.mock(assert_all_called=False) as router:
            routes = _mock_routes(router)

            async def consume() -> list[Any]:
                stream = await getattr(pc.assistants, method)(
                    assistant_name="test-assistant",
                    messages=[{"content": "Hi"}],
                    stream=True,
                    timeout=value,
                )
                return [chunk async for chunk in stream]

            with pytest.raises(error, match=r"^timeout must be"):
                await consume()
    assert all(len(route.calls) == 0 for route in routes)
