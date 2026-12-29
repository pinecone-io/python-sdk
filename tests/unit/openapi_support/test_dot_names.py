"""Request lines for names and IDs that hold dots, recorded by a local server."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from pinecone import Pinecone, PineconeAsyncio
from pinecone.config.openapi_configuration import Configuration
from pinecone.openapi_support.api_client_utils import build_request_url

RECORD = [{"_id": "1", "text": "a"}]
QUERY = {"top_k": 1, "inputs": {"text": "a"}}

OPERATIONS: dict[str, tuple[Callable[[Any, Any, str], Any], str]] = {
    "describe_index": (lambda pc, index, name: pc.describe_index(name), "GET /indexes/{}"),
    "delete_index": (lambda pc, index, name: pc.delete_index(name, -1), "DELETE /indexes/{}"),
    "describe_collection": (
        lambda pc, index, name: pc.describe_collection(name),
        "GET /collections/{}",
    ),
    "delete_collection": (
        lambda pc, index, name: pc.delete_collection(name),
        "DELETE /collections/{}",
    ),
    "create_backup": (
        lambda pc, index, name: pc.create_backup(index_name=name, backup_name="b"),
        "POST /indexes/{}/backups",
    ),
    "describe_backup": (
        lambda pc, index, name: pc.describe_backup(backup_id=name),
        "GET /backups/{}",
    ),
    "describe_restore_job": (
        lambda pc, index, name: pc.describe_restore_job(job_id=name),
        "GET /restore-jobs/{}",
    ),
    "get_model": (
        lambda pc, index, name: pc.inference.get_model(model_name=name),
        "GET /models/{}",
    ),
    "describe_namespace": (
        lambda pc, index, name: index.describe_namespace(namespace=name),
        "GET /namespaces/{}",
    ),
    "delete_namespace": (
        lambda pc, index, name: index.delete_namespace(namespace=name),
        "DELETE /namespaces/{}",
    ),
    "upsert_records": (
        lambda pc, index, name: index.upsert_records(name, RECORD),
        "POST /records/namespaces/{}/upsert",
    ),
    "search": (
        lambda pc, index, name: index.search(name, QUERY),
        "POST /records/namespaces/{}/search",
    ),
    "describe_import": (
        lambda pc, index, name: index.describe_import(name),
        "GET /bulk/imports/{}",
    ),
    "cancel_import": (lambda pc, index, name: index.cancel_import(name), "DELETE /bulk/imports/{}"),
}

DOT_NAMES = {".": "%2E", "..": "%2E%2E"}

OTHER_NAMES = {
    "products": "products",
    "my-index_1~x": "my-index_1~x",
    "a..b": "a..b",
    "v1.2": "v1.2",
    ".hidden": ".hidden",
    "end.": "end.",
    "...": "...",
    "..a": "..a",
    "a b": "a%20b",
    "%2E": "%252E",
    "%2E%2E": "%252E%252E",
    "a%2Fb": "a%252Fb",
    "a%20b": "a%2520b",
    "a/b": "a%2Fb",
    "../x": "..%2Fx",
    "é": "%C3%A9",
}


class _Recorder(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _record(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.lines.append(self.requestline)  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST = do_DELETE = _record


@pytest.fixture
def server() -> Iterator[ThreadingHTTPServer]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    httpd.daemon_threads = True
    httpd.lines = []  # type: ignore[attr-defined]
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _swallow_empty_reply(error: Exception) -> None:
    """Let through only the failure to read the server's empty reply."""
    if not isinstance(error, (AttributeError, KeyError, TypeError)):
        raise error


def _sync_lines(server: Any, call: Callable[[Any, Any, str], Any], names: list[str]) -> list[str]:
    host = f"http://127.0.0.1:{server.server_port}"
    pc = Pinecone(api_key="test", host=host)
    index = pc.Index(host=host)
    for name in names:
        try:
            call(pc, index, name)
        except Exception as error:
            _swallow_empty_reply(error)
    return list(server.lines)


def _async_lines(server: Any, call: Callable[[Any, Any, str], Any], names: list[str]) -> list[str]:
    pytest.importorskip("aiohttp_retry")
    host = f"http://127.0.0.1:{server.server_port}"

    async def run() -> None:
        async with PineconeAsyncio(api_key="test", host=host) as pc:
            async with pc.IndexAsyncio(host=host) as index:
                for name in names:
                    try:
                        await call(pc, index, name)
                    except Exception as error:
                        _swallow_empty_reply(error)

    asyncio.run(run())
    return list(server.lines)


@pytest.mark.parametrize("lines", [_sync_lines, _async_lines], ids=["sync", "async"])
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("names", [DOT_NAMES, OTHER_NAMES], ids=["dot-names", "other-names"])
def test_name_reaches_the_server(
    server: Any, lines: Callable[..., list[str]], operation: str, names: dict[str, str]
) -> None:
    call, template = OPERATIONS[operation]
    expected = [f"{template.format(encoded)} HTTP/1.1" for encoded in names.values()]
    assert lines(server, call, list(names)) == expected


@pytest.mark.parametrize("lines", [_sync_lines, _async_lines], ids=["sync", "async"])
def test_query_values_are_sent_as_before(server: Any, lines: Callable[..., list[str]]) -> None:
    def fetch(pc: Any, index: Any, name: str) -> Any:
        return index.fetch(ids=[name], namespace=name)

    assert lines(server, fetch, [".", "..", "%2E", "v1.2"]) == [
        "GET /vectors/fetch?namespace=.&ids=. HTTP/1.1",
        "GET /vectors/fetch?namespace=..&ids=.. HTTP/1.1",
        "GET /vectors/fetch?namespace=%252E&ids=%252E HTTP/1.1",
        "GET /vectors/fetch?namespace=v1.2&ids=v1.2 HTTP/1.1",
    ]


@pytest.mark.parametrize("lines", [_sync_lines, _async_lines], ids=["sync", "async"])
def test_a_dot_name_beside_query_values(server: Any, lines: Callable[..., list[str]]) -> None:
    def list_backups(pc: Any, index: Any, name: str) -> Any:
        return pc.list_backups(index_name=name, limit=5, pagination_token="a.b")

    assert lines(server, list_backups, [".."]) == [
        "GET /indexes/%2E%2E/backups?limit=5&paginationToken=a.b HTTP/1.1"
    ]


@pytest.mark.parametrize(("value", "encoded"), [*DOT_NAMES.items(), *OTHER_NAMES.items()])
def test_build_request_url(value: str, encoded: str) -> None:
    url = build_request_url(
        config=Configuration(host="https://example.test"),
        processed_path_params=[("name", value)],
        resource_path="/things/{name}/parts",
        _host=None,
    )
    assert url == f"https://example.test/things/{encoded}/parts"
