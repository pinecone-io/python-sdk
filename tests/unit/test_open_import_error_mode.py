"""An import ``error_mode`` the SDK does not list reaches the wire as given.

The spec's request enums are open, so the server, not the SDK, decides whether
an import mode it added after this release is valid. A blank mode is still
refused before any request.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from pinecone import Index
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import PineconeValueError
from pinecone.grpc import GrpcIndex

INDEX_HOST = "test-index-abc123.svc.pinecone.io"
IMPORTS_URL = f"https://{INDEX_HOST}/bulk/imports"


@respx.mock
def test_start_import_sends_an_unknown_error_mode() -> None:
    route = respx.post(IMPORTS_URL).mock(return_value=httpx.Response(200, json={"id": "import-1"}))

    Index(host=INDEX_HOST, api_key="k").start_import(uri="s3://b/d/", error_mode="Skip")

    assert json.loads(route.calls.last.request.content)["errorMode"] == {"onError": "skip"}


@respx.mock
async def test_async_start_import_sends_an_unknown_error_mode() -> None:
    route = respx.post(IMPORTS_URL).mock(return_value=httpx.Response(200, json={"id": "import-1"}))

    async with AsyncIndex(host=INDEX_HOST, api_key="k") as index:
        await index.start_import(uri="s3://b/d/", error_mode="Skip")

    assert json.loads(route.calls.last.request.content)["errorMode"] == {"onError": "skip"}


@respx.mock
def test_grpc_start_import_sends_an_unknown_error_mode() -> None:
    route = respx.post(IMPORTS_URL).mock(return_value=httpx.Response(200, json={"id": "import-1"}))
    module = MagicMock()
    module.GrpcChannel.return_value = MagicMock()
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        index = GrpcIndex(host=INDEX_HOST, api_key="k")

    index.start_import(uri="s3://b/d/", error_mode="Skip")

    assert json.loads(route.calls.last.request.content)["errorMode"] == {"onError": "skip"}


def test_start_import_refuses_a_blank_error_mode() -> None:
    with respx.mock:
        route = respx.post(IMPORTS_URL)
        with pytest.raises(PineconeValueError, match="error_mode"):
            Index(host=INDEX_HOST, api_key="k").start_import(uri="s3://b/d/", error_mode="")
        assert route.call_count == 0
