"""A client-level ``timeout=float("inf")`` means no deadline on every REST path.

Most of these go over a real local socket: the sync transport raised
``OverflowError`` setting an infinite socket timeout, which a mocked transport
never reaches. The streaming chat tests check the timeout handed to httpx.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import respx

from pinecone import AsyncIndex, AsyncPinecone, Index, Pinecone
from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient
from tests.factories import make_assistant_response

INF = float("inf")
_BODY = b'{"matches": [], "namespace": ""}'


class _Server:
    def __init__(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _reply(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                server.requests.append(f"{self.command} {self.path}")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(_BODY)))
                self.end_headers()
                self.wfile.write(_BODY)

            def do_GET(self) -> None:
                self._reply()

            def do_POST(self) -> None:
                self._reply()

            def do_PUT(self) -> None:
                self._reply()

            def do_PATCH(self) -> None:
                self._reply()

            def do_DELETE(self) -> None:
                self._reply()

            def log_message(self, *args: object) -> None:
                pass

        self.requests: list[str] = []
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def server() -> Iterator[_Server]:
    srv = _Server()
    yield srv
    srv.close()


def _config(server: _Server) -> PineconeConfig:
    return PineconeConfig(api_key="test-key", host=server.url, timeout=INF)


_SYNC_CALLS: dict[str, Callable[[HTTPClient], object]] = {
    "post": lambda c: c.post("/query", json={"topK": 1}),
    "post_with_params": lambda c: c.post("/query", json={"topK": 1}, params={"a": "b"}),
    "get": lambda c: c.get("/describe_index_stats"),
    "put": lambda c: c.put("/x", json={}),
    "patch": lambda c: c.patch("/x", json={}),
    "delete": lambda c: c.delete("/x"),
}


def _sync_stream(client: HTTPClient, timeout: float | None) -> None:
    with client.stream("GET", "/chat", timeout=timeout) as response:
        response.read()


@pytest.mark.parametrize("call", sorted(_SYNC_CALLS))
def test_sync_rest_call_has_no_deadline(server: _Server, call: str) -> None:
    client = HTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    try:
        _SYNC_CALLS[call](client)
    finally:
        client.close()
    assert len(server.requests) == 1


@pytest.mark.parametrize("timeout", [None, INF], ids=["client", "stream_floor"])
def test_sync_stream_has_no_deadline(server: _Server, timeout: float | None) -> None:
    client = HTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    try:
        _sync_stream(client, timeout)
    finally:
        client.close()
    assert server.requests == ["GET /chat"]


@pytest.mark.parametrize("timeout", [None, INF], ids=["client", "stream_floor"])
async def test_async_stream_has_no_deadline(server: _Server, timeout: float | None) -> None:
    client = AsyncHTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    try:
        async with client.stream("GET", "/chat", timeout=timeout) as response:
            await response.aread()
    finally:
        await client.close()
    assert server.requests == ["GET /chat"]


async def test_async_rest_call_has_no_deadline(server: _Server) -> None:
    client = AsyncHTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    try:
        await client.post("/query", json={"topK": 1})
        await client.get("/describe_index_stats")
    finally:
        await client.close()
    assert len(server.requests) == 2


def test_sync_index_query_has_no_deadline(server: _Server) -> None:
    with Index(host=server.url, api_key="test-key", timeout=INF) as index:
        index.query(vector=[0.1, 0.2], top_k=1)
    assert server.requests == ["POST /query"]


async def test_async_index_query_has_no_deadline(server: _Server) -> None:
    async with AsyncIndex(host=server.url, api_key="test-key", timeout=INF) as index:
        await index.query(vector=[0.1, 0.2], top_k=1)
    assert server.requests == ["POST /query"]


def test_per_call_timeout_still_applies_over_infinite_client(server: _Server) -> None:
    with Index(host=server.url, api_key="test-key", timeout=INF) as index:
        index.query(vector=[0.1, 0.2], top_k=1, timeout=5)
    assert server.requests == ["POST /query"]


CONTROL_URL = "https://api.test.pinecone.io"
CHAT_URL = "https://test-assistant-abc123.svc.pinecone.io/assistant/chat/test-assistant"
SSE_BODY = (
    b'data: {"type": "message_start", "model": "gpt-4o", "role": "assistant"}\n'
    b'data: {"type": "message_end", "id": "end1",'
    b' "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}}\n'
)


def _mock_chat(router: respx.MockRouter) -> respx.Route:
    router.get(f"{CONTROL_URL}/assistant/assistants/test-assistant").mock(
        return_value=httpx.Response(200, json=make_assistant_response())
    )
    return router.post(CHAT_URL).mock(return_value=httpx.Response(200, content=SSE_BODY))


def test_sync_streaming_chat_has_no_deadline() -> None:
    pc = Pinecone(api_key="test-key", host=CONTROL_URL, timeout=INF)
    with respx.mock(assert_all_called=False) as router:
        chat = _mock_chat(router)
        chunks = list(
            pc.assistants.chat(
                assistant_name="test-assistant", messages=[{"content": "Hi"}], stream=True
            )
        )
    assert len(chunks) == 2
    assert len(chat.calls) == 1
    assert chat.calls[0].request.extensions["timeout"]["read"] is None


async def test_async_streaming_chat_has_no_deadline() -> None:
    async with AsyncPinecone(api_key="test-key", host=CONTROL_URL, timeout=INF) as pc:
        with respx.mock(assert_all_called=False) as router:
            chat = _mock_chat(router)
            stream = await pc.assistants.chat(
                assistant_name="test-assistant", messages=[{"content": "Hi"}], stream=True
            )
            chunks = [chunk async for chunk in stream]  # type: ignore[union-attr]
    assert len(chunks) == 2
    assert len(chat.calls) == 1
    assert chat.calls[0].request.extensions["timeout"]["read"] is None
