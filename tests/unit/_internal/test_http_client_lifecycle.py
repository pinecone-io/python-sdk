"""Closed clients refuse requests, and an async client survives a change of event loop.

Driven against a real HTTP/1.1 server on loopback, so pooled keep-alive
connections exist and the event-loop binding they carry is real.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pinecone import AsyncIndex, Index
from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient
from pinecone.errors.exceptions import PineconeError

_QUERY_BODY = b'{"matches": [], "namespace": ""}'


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
                self.send_header("Content-Length", str(len(_QUERY_BODY)))
                self.end_headers()
                self.wfile.write(_QUERY_BODY)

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
    return PineconeConfig(api_key="test-key", host=server.url)


_SYNC_CALLS: dict[str, Callable[[HTTPClient], object]] = {
    "post": lambda c: c.post("/query", json={"topK": 1}),
    "post_with_params": lambda c: c.post("/query", json={"topK": 1}, params={"a": "b"}),
    "get": lambda c: c.get("/describe_index_stats"),
    "put": lambda c: c.put("/x", json={}),
    "patch": lambda c: c.patch("/x", json={}),
    "delete": lambda c: c.delete("/x"),
}


@pytest.mark.parametrize("call", list(_SYNC_CALLS.values()), ids=list(_SYNC_CALLS))
def test_sync_client_refuses_every_verb_after_close(
    server: _Server, call: Callable[[HTTPClient], object]
) -> None:
    client = HTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    call(client)
    client.close()
    server.requests.clear()

    with pytest.raises(PineconeError, match="has been closed"):
        call(client)
    assert server.requests == []


def test_sync_client_refuses_stream_after_close(server: _Server) -> None:
    client = HTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    client.close()
    with pytest.raises(PineconeError, match="has been closed"):
        with client.stream("POST", "/chat"):
            pass
    assert server.requests == []


def test_index_query_after_close_raises_instead_of_reconnecting(server: _Server) -> None:
    index = Index(host=server.url, api_key="test-key")
    index.query(vector=[0.1, 0.2], top_k=1)
    index.close()
    server.requests.clear()

    with pytest.raises(PineconeError, match="has been closed"):
        index.query(vector=[0.1, 0.2], top_k=1)
    with pytest.raises(PineconeError, match="has been closed"):
        index.fetch(ids=["a"])
    assert server.requests == []


def test_async_client_works_across_successive_asyncio_run_calls(server: _Server) -> None:
    client = AsyncHTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    for _ in range(4):
        response = asyncio.run(client.get("/describe_index_stats"))
        assert response.status_code == 200
    assert len(server.requests) == 4


def test_async_index_works_across_successive_asyncio_run_calls(server: _Server) -> None:
    index = AsyncIndex(host=server.url, api_key="test-key")
    for _ in range(4):
        result = asyncio.run(index.query(vector=[0.1, 0.2], top_k=1))
        assert result.matches == []


def test_async_client_refuses_a_second_running_loop(server: _Server) -> None:
    client = AsyncHTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    other_loop = asyncio.new_event_loop()
    thread = threading.Thread(target=other_loop.run_forever, daemon=True)
    thread.start()
    try:
        asyncio.run_coroutine_threadsafe(client.get("/x"), other_loop).result(timeout=10)

        with pytest.raises(PineconeError, match="one client per event loop"):
            asyncio.run(client.get("/x"))
    finally:
        other_loop.call_soon_threadsafe(other_loop.stop)
        thread.join(timeout=10)
        other_loop.close()


def test_async_client_refuses_requests_after_close(server: _Server) -> None:
    client = AsyncHTTPClient(_config(server), CONTROL_PLANE_API_VERSION)

    async def use_then_close() -> None:
        await client.post("/query", json={"topK": 1})
        await client.close()
        with pytest.raises(PineconeError, match="has been closed"):
            await client.post("/query", json={"topK": 1})
        with pytest.raises(PineconeError, match="has been closed"):
            async with client.stream("POST", "/chat"):
                pass

    asyncio.run(use_then_close())
    assert server.requests == ["POST /query"]


def test_async_close_after_the_loop_changed_does_not_raise(server: _Server) -> None:
    client = AsyncHTTPClient(_config(server), CONTROL_PLANE_API_VERSION)
    asyncio.run(client.get("/x"))
    asyncio.run(client.close())
    with pytest.raises(PineconeError, match="has been closed"):
        asyncio.run(client.get("/x"))
