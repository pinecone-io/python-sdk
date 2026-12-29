"""The request line each operation sends for the names and IDs it is given.

Requests go to a server on the loopback interface, so every assertion is on the
bytes that left the client.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import json
import sys
import threading
import uuid
from collections.abc import Callable, Iterator
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from pinecone import AsyncIndex, AsyncPinecone, Index, Pinecone
from pinecone._internal.config import PineconeConfig
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient, _prepare_path
from pinecone._internal.path_params import encode_path_param
from pinecone.admin.api_keys import ApiKeys
from pinecone.admin.organizations import Organizations
from pinecone.admin.projects import Projects
from pinecone.grpc import GrpcIndex

Op = Callable[[Any, Any], Any]


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client may close a stream before the server has finished with it."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class RecordingServer:
    """Answers every request with the same body and keeps the request lines."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                recorder.lines.append(self.requestline.removesuffix(" HTTP/1.1"))
                body = json.dumps(
                    {
                        "host": recorder.url,
                        "id": "server-1",
                        "name": "n",
                        "status": "Ready",
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _answer  # noqa: N815

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._server = _QuietServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture(scope="module")
def recording_server() -> Iterator[RecordingServer]:
    server = RecordingServer()
    yield server
    server.close()


@pytest.fixture
def server(recording_server: RecordingServer, monkeypatch: pytest.MonkeyPatch) -> RecordingServer:
    for name in (
        "PINECONE_CONTROLLER_HOST",
        "PINECONE_PLUGIN_ASSISTANT_CONTROL_HOST",
        "PINECONE_PLUGIN_ASSISTANT_DATA_HOST",
        "PINECONE_ADDITIONAL_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)
    recording_server.lines.clear()
    return recording_server


def _stub_body() -> contextlib.AbstractContextManager[None]:
    """The one stub body cannot satisfy every response model."""
    return contextlib.suppress(Exception)


def _send_sync(server: RecordingServer, op: Op, value: Any) -> list[str]:
    config = PineconeConfig(api_key="k", host=server.url)
    http = HTTPClient(config, "2025-10")
    pc = Pinecone(api_key="k", host=server.url)
    clients = SimpleNamespace(
        pc=pc,
        index=Index(host=server.url, api_key="k"),
        grpc=GrpcIndex(host=server.url, api_key="k", secure=False),
        preview_index=pc.preview.index(host=server.url),
        organizations=Organizations(http=http),
        projects=Projects(http=http),
        api_keys=ApiKeys(http=http),
    )
    with _stub_body():
        result = op(clients, value)
        if hasattr(result, "__iter__"):
            list(result)
    for client in (pc, clients.index, clients.grpc, http):
        client.close()
    return list(server.lines)


def _send_async(server: RecordingServer, op: Op, value: Any) -> list[str]:
    async def send() -> None:
        pc = AsyncPinecone(api_key="k", host=server.url)
        index = AsyncIndex(host=server.url, api_key="k")
        clients = SimpleNamespace(
            pc=pc, index=index, preview_index=pc.preview.index(host=server.url)
        )
        with _stub_body():
            result = op(clients, value)
            if inspect.isawaitable(result):
                result = await result
            if hasattr(result, "__aiter__"):
                async for _ in result:
                    pass
        await index.close()
        await pc.close()

    asyncio.run(send())
    return list(server.lines)


_DESCRIBE = "GET /assistant/assistants/{0}"
_MESSAGES = [{"role": "user", "content": "hi"}]
_RECORDS = [{"_id": "1", "text": "t"}]
_DOCUMENTS = [{"_id": "1", "body": "t"}]

BOTH_LANES: list[tuple[str, Op, list[str]]] = [
    ("index_describe", lambda c, v: c.pc.indexes.describe(v), ["GET /indexes/{0}"]),
    ("index_delete", lambda c, v: c.pc.indexes.delete(v, timeout=-1), ["DELETE /indexes/{0}"]),
    (
        "index_configure",
        lambda c, v: c.pc.indexes.configure(v, tags={"a": "b"}),
        ["PATCH /indexes/{0}"],
    ),
    ("collection_describe", lambda c, v: c.pc.collections.describe(v), ["GET /collections/{0}"]),
    ("collection_delete", lambda c, v: c.pc.collections.delete(v), ["DELETE /collections/{0}"]),
    (
        "backup_create",
        lambda c, v: c.pc.backups.create(index_name=v, name="b"),
        ["POST /indexes/{0}/backups"],
    ),
    (
        "backup_list",
        lambda c, v: c.pc.backups.list(index_name=v, limit=5),
        ["GET /indexes/{0}/backups?limit=5"],
    ),
    ("backup_describe", lambda c, v: c.pc.backups.describe(backup_id=v), ["GET /backups/{0}"]),
    ("backup_delete", lambda c, v: c.pc.backups.delete(backup_id=v), ["DELETE /backups/{0}"]),
    (
        "create_index_from_backup",
        lambda c, v: c.pc.create_index_from_backup(name="i", backup_id=v, timeout=-1),
        ["POST /backups/{0}/create-index"],
    ),
    (
        "restore_job_describe",
        lambda c, v: c.pc.restore_jobs.describe(job_id=v),
        ["GET /restore-jobs/{0}"],
    ),
    ("model_get", lambda c, v: c.pc.inference.get_model(model=v), ["GET /models/{0}"]),
    (
        "namespace_describe",
        lambda c, v: c.index.describe_namespace(name=v),
        ["GET /namespaces/{0}"],
    ),
    (
        "namespace_delete",
        lambda c, v: c.index.delete_namespace(name=v),
        ["DELETE /namespaces/{0}"],
    ),
    ("import_describe", lambda c, v: c.index.describe_import(v), ["GET /bulk/imports/{0}"]),
    ("import_cancel", lambda c, v: c.index.cancel_import(v), ["DELETE /bulk/imports/{0}"]),
    (
        "records_upsert",
        lambda c, v: c.index.upsert_records(namespace=v, records=_RECORDS),
        ["POST /records/namespaces/{0}/upsert"],
    ),
    (
        "records_search",
        lambda c, v: c.index.search(namespace=v, top_k=1, inputs={"text": "t"}),
        ["POST /records/namespaces/{0}/search"],
    ),
    ("assistant_describe", lambda c, v: c.pc.assistants.describe(name=v), [_DESCRIBE]),
    (
        "assistant_create_polls",
        lambda c, v: c.pc.assistants.create(name=v),
        ["POST /assistant/assistants", _DESCRIBE],
    ),
    (
        "assistant_update",
        lambda c, v: c.pc.assistants.update(name=v, instructions="x"),
        ["PATCH /assistant/assistants/{0}"],
    ),
    (
        "assistant_delete",
        lambda c, v: c.pc.assistants.delete(name=v, timeout=-1),
        ["DELETE /assistant/assistants/{0}"],
    ),
    (
        "assistant_chat",
        lambda c, v: c.pc.assistants.chat(assistant_name=v, messages=_MESSAGES),
        [_DESCRIBE, "POST /assistant/chat/{0}"],
    ),
    (
        "assistant_chat_stream",
        lambda c, v: c.pc.assistants.chat(assistant_name=v, messages=_MESSAGES, stream=True),
        [_DESCRIBE, "POST /assistant/chat/{0}"],
    ),
    (
        "assistant_chat_completions",
        lambda c, v: c.pc.assistants.chat_completions(assistant_name=v, messages=_MESSAGES),
        [_DESCRIBE, "POST /assistant/chat/{0}/chat/completions"],
    ),
    (
        "assistant_chat_completions_stream",
        lambda c, v: c.pc.assistants.chat_completions(
            assistant_name=v, messages=_MESSAGES, stream=True
        ),
        [_DESCRIBE, "POST /assistant/chat/{0}/chat/completions"],
    ),
    (
        "assistant_context",
        lambda c, v: c.pc.assistants.context(assistant_name=v, query="q"),
        [_DESCRIBE, "POST /assistant/chat/{0}/context"],
    ),
    (
        "file_describe",
        lambda c, v: c.pc.assistants.describe_file(assistant_name=v, file_id=v),
        [_DESCRIBE, "GET /assistant/files/{0}/{0}"],
    ),
    (
        "file_list_page",
        lambda c, v: c.pc.assistants.list_files_page(assistant_name=v, limit=5),
        [_DESCRIBE, "GET /assistant/files/{0}?limit=5"],
    ),
    (
        "file_delete",
        lambda c, v: c.pc.assistants.delete_file(assistant_name=v, file_id=v, timeout=-1),
        [_DESCRIBE, "DELETE /assistant/files/{0}/{0}"],
    ),
    (
        "file_upload_polls",
        lambda c, v: c.pc.assistants.upload_file(assistant_name=v, file_stream=io.BytesIO(b"x")),
        [_DESCRIBE, "POST /assistant/files/{0}", "GET /assistant/files/{0}/server-1"],
    ),
    (
        "file_upload_with_id_polls",
        lambda c, v: c.pc.assistants.upload_file(
            assistant_name=v, file_stream=io.BytesIO(b"x"), file_id=v
        ),
        [
            _DESCRIBE,
            _DESCRIBE,
            "PUT /assistant/files/{0}/{0}",
            "GET /assistant/operations/{0}/server-1",
            "GET /assistant/files/{0}/{0}",
        ],
    ),
    ("preview_describe", lambda c, v: c.pc.preview.indexes.describe(v), ["GET /indexes/{0}"]),
    (
        "preview_delete",
        lambda c, v: c.pc.preview.indexes.delete(v, timeout=-1),
        ["DELETE /indexes/{0}"],
    ),
    (
        "preview_configure",
        lambda c, v: c.pc.preview.indexes.configure(v, tags={"a": "b"}),
        ["PATCH /indexes/{0}"],
    ),
    (
        "preview_create_backup",
        lambda c, v: c.pc.preview.indexes.create_backup(v),
        ["POST /indexes/{0}/backups"],
    ),
    (
        "preview_list_backups",
        lambda c, v: c.pc.preview.indexes.list_backups(v),
        ["GET /indexes/{0}/backups"],
    ),
    (
        "preview_describe_backup",
        lambda c, v: c.pc.preview.indexes.describe_backup(v),
        ["GET /backups/{0}"],
    ),
    (
        "preview_documents_upsert",
        lambda c, v: c.preview_index.documents.upsert(namespace=v, documents=_DOCUMENTS),
        ["POST /namespaces/{0}/documents/upsert"],
    ),
    (
        "preview_documents_search",
        lambda c, v: c.preview_index.documents.search(
            namespace=v, top_k=1, score_by=[{"type": "text", "field": "body", "query": "q"}]
        ),
        ["POST /namespaces/{0}/documents/search"],
    ),
    (
        "preview_documents_fetch",
        lambda c, v: c.preview_index.documents.fetch(namespace=v, ids=["1"]),
        ["POST /namespaces/{0}/documents/fetch"],
    ),
    (
        "preview_documents_delete",
        lambda c, v: c.preview_index.documents.delete(namespace=v, ids=["1"]),
        ["POST /namespaces/{0}/documents/delete"],
    ),
]

SYNC_ONLY: list[tuple[str, Op, list[str]]] = [
    (
        "organization_describe",
        lambda c, v: c.organizations.describe(organization_id=v),
        ["GET /admin/organizations/{0}"],
    ),
    (
        "organization_update",
        lambda c, v: c.organizations.update(organization_id=v, name="n"),
        ["PATCH /admin/organizations/{0}"],
    ),
    (
        "organization_delete",
        lambda c, v: c.organizations.delete(organization_id=v),
        ["DELETE /admin/organizations/{0}"],
    ),
    (
        "project_describe",
        lambda c, v: c.projects.describe(project_id=v),
        ["GET /admin/projects/{0}"],
    ),
    (
        "project_update",
        lambda c, v: c.projects.update(project_id=v, name="n"),
        ["PATCH /admin/projects/{0}"],
    ),
    (
        "project_delete",
        lambda c, v: c.projects.delete(project_id=v),
        ["DELETE /admin/projects/{0}"],
    ),
    (
        "api_key_list",
        lambda c, v: c.api_keys.list(project_id=v),
        ["GET /admin/projects/{0}/api-keys"],
    ),
    (
        "api_key_create",
        lambda c, v: c.api_keys.create(project_id=v, name="n"),
        ["POST /admin/projects/{0}/api-keys"],
    ),
    (
        "api_key_describe",
        lambda c, v: c.api_keys.describe(api_key_id=v),
        ["GET /admin/api-keys/{0}"],
    ),
    (
        "api_key_update",
        lambda c, v: c.api_keys.update(api_key_id=v, name="n"),
        ["PATCH /admin/api-keys/{0}"],
    ),
    (
        "api_key_delete",
        lambda c, v: c.api_keys.delete(api_key_id=v),
        ["DELETE /admin/api-keys/{0}"],
    ),
    (
        "grpc_records_upsert",
        lambda c, v: c.grpc.upsert_records(namespace=v, records=_RECORDS),
        ["POST /records/namespaces/{0}/upsert"],
    ),
    (
        "grpc_records_search",
        lambda c, v: c.grpc.search(namespace=v, top_k=1, inputs={"text": "t"}),
        ["POST /records/namespaces/{0}/search"],
    ),
    ("grpc_import_describe", lambda c, v: c.grpc.describe_import(v), ["GET /bulk/imports/{0}"]),
    ("grpc_import_cancel", lambda c, v: c.grpc.cancel_import(v), ["DELETE /bulk/imports/{0}"]),
]


def _rows() -> list[Any]:
    lanes = [("sync", _send_sync, BOTH_LANES + SYNC_ONLY), ("async", _send_async, BOTH_LANES)]
    return [
        pytest.param(send, op, expected, id=f"{lane}-{name}")
        for lane, send, ops in lanes
        for name, op, expected in ops
    ]


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        pytest.param("docs-v1.2_x~Y", "docs-v1.2_x~Y", id="ordinary"),
        pytest.param("a/b?c#d%2Fé", "a%2Fb%3Fc%23d%252F%C3%A9", id="reserved"),
        pytest.param(".", "%2E", id="dot"),
        pytest.param("..", "%2E%2E", id="dotdot"),
    ],
)
@pytest.mark.parametrize(("send", "op", "expected"), _rows())
def test_operation_sends_the_name_it_was_given(
    server: RecordingServer,
    send: Callable[[RecordingServer, Op, Any], list[str]],
    op: Op,
    expected: list[str],
    value: str,
    encoded: str,
) -> None:
    assert send(server, op, value) == [line.format(encoded) for line in expected]


class _Tenant(str, Enum):
    ACME = "acme"


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        ("my-index", "my-index"),
        ("my.index", "my.index"),
        ("a..b", "a..b"),
        ("...", "..."),
        ("UPPER_lower~1", "UPPER_lower~1"),
        ("two words", "two%20words"),
        ("naïve-名", "na%C3%AFve-%E5%90%8D"),
        ("a/b", "a%2Fb"),
        ("/", "%2F"),
        ("a?b=c&d", "a%3Fb%3Dc%26d"),
        ("a#b", "a%23b"),
        ("a%2Fb", "a%252Fb"),
        ("%2E%2E", "%252E%252E"),
        ("a+b:c@d", "a%2Bb%3Ac%40d"),
        ("tab\there", "tab%09here"),
        (_Tenant.ACME, f"{_Tenant.ACME}"),
    ],
)
@pytest.mark.parametrize("send", [_send_sync, _send_async], ids=["sync", "async"])
def test_namespace_value_fills_one_segment(
    server: RecordingServer,
    send: Callable[[RecordingServer, Op, Any], list[str]],
    value: Any,
    encoded: str,
) -> None:
    lines = send(server, lambda c, v: c.index.upsert_records(namespace=v, records=_RECORDS), value)
    assert lines == [f"POST /records/namespaces/{encoded}/upsert"]


@pytest.mark.parametrize("value", [12, uuid.UUID(int=1)], ids=["int", "uuid"])
@pytest.mark.parametrize("send", [_send_sync, _send_async], ids=["sync", "async"])
def test_non_string_id_is_still_accepted(
    server: RecordingServer, send: Callable[[RecordingServer, Op, Any], list[str]], value: Any
) -> None:
    lines = send(server, lambda c, v: c.pc.assistants.describe(name=v), value)
    assert lines == [f"GET /assistant/assistants/{value}"]


@pytest.mark.parametrize("send", [_send_sync, _send_async], ids=["sync", "async"])
def test_query_string_values_are_sent_as_query_values(
    server: RecordingServer, send: Callable[[RecordingServer, Op, Any], list[str]]
) -> None:
    fetch = send(server, lambda c, v: c.index.fetch(ids=v, namespace=".."), ["a/b", "..", "c%2Fd"])
    assert fetch == ["GET /vectors/fetch?ids=a%2Fb&ids=..&ids=c%252Fd&namespace=.."]

    server.lines.clear()
    token = "eyJ/a+b=="
    listed = send(
        server, lambda c, v: c.index.list_paginated(prefix="./x", pagination_token=v), token
    )
    assert len(listed) == 1
    path, _, query = listed[0].partition("?")
    assert path == "GET /vectors/list"
    assert "prefix=.%2Fx" in query.split("&")
    assert "paginationToken=eyJ%2Fa%2Bb%3D%3D" in query.split("&")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/namespaces/..", "/namespaces/%2E%2E"),
        ("/namespaces/.", "/namespaces/%2E"),
        ("/a/./b/../c", "/a/%2E/b/%2E%2E/c"),
        ("/namespaces/a..b", "/namespaces/a..b"),
        ("/namespaces/...", "/namespaces/..."),
        ("/namespaces/%2E%2E", "/namespaces/%2E%2E"),
        ("/indexes/x?a=/../b", "/indexes/x?a=/../b"),
        ("/indexes/./x?a=/./b", "/indexes/%2E/x?a=/./b"),
        ("/indexes/../x#/../y?z", "/indexes/%2E%2E/x#/../y?z"),
        ("/", "/"),
        ("", ""),
    ],
)
def test_prepare_path_rewrites_only_whole_dot_segments(path: str, expected: str) -> None:
    assert _prepare_path(path) == expected
    assert _prepare_path(expected) == expected


@pytest.mark.parametrize("verb", ["get", "post", "put", "patch", "delete", "stream"])
@pytest.mark.parametrize("lane", ["sync", "async"])
def test_every_client_method_keeps_a_dot_segment(
    server: RecordingServer, verb: str, lane: str
) -> None:
    config = PineconeConfig(api_key="k", host=server.url)

    def send_sync() -> None:
        client = HTTPClient(config, "2025-10")
        for _ in range(2):
            if verb == "stream":
                with client.stream("GET", "/namespaces/.."):
                    pass
            else:
                getattr(client, verb)("/namespaces/..")
        client.close()

    async def send_async() -> None:
        client = AsyncHTTPClient(config, "2025-10")
        for _ in range(2):
            if verb == "stream":
                async with client.stream("GET", "/namespaces/.."):
                    pass
            else:
                await getattr(client, verb)("/namespaces/..")
        await client.close()

    if lane == "sync":
        send_sync()
    else:
        asyncio.run(send_async())

    method = "GET" if verb == "stream" else verb.upper()
    assert server.lines == [f"{method} /namespaces/%2E%2E"] * 2


def test_encode_path_param_formats_like_an_f_string() -> None:
    assert encode_path_param(_Tenant.ACME) == f"{_Tenant.ACME}"
    assert encode_path_param(None) == "None"
