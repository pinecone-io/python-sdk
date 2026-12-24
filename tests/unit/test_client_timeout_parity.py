"""A per-call ``timeout`` reaches the request on Index, AsyncIndex and GrpcIndex.

``tests/unit/architecture/test_data_plane_timeout.py`` checks that every method accepts one.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from pinecone import AsyncIndex, Index
from pinecone.grpc import GrpcIndex
from tests.factories import make_namespace_description_response

INDEX_HOST = "test-index-abc1234.svc.us-east1-gcp.pinecone.io"
INDEX_HOST_HTTPS = f"https://{INDEX_HOST}"
_DEFAULT_TIMEOUT = 30.0  # matches PineconeConfig.timeout default


def _request_timeout(route: respx.Route) -> float | None:
    """Return the read-timeout (seconds) recorded on the last httpx request for a route.

    httpx stores timeout as a dict in request.extensions["timeout"] with keys
    connect/read/write/pool. We check 'read' as the most meaningful for data-plane calls.
    """
    ext: dict[str, float] | None = route.calls.last.request.extensions.get("timeout")
    if ext is None:
        return None
    return ext.get("read")


_QUERY_RESPONSE = {
    "matches": [{"id": "v1", "score": 0.9}],
    "namespace": "",
    "usage": {"readUnits": 1},
}


def _make_index() -> Index:
    return Index(host=INDEX_HOST, api_key="test-key")


def _make_async_index() -> AsyncIndex:
    return AsyncIndex(host=INDEX_HOST, api_key="test-key")


def _make_grpc_index() -> GrpcIndex:
    mock_channel = MagicMock()
    mock_channel.query.return_value = {"matches": [], "namespace": ""}
    mock_channel.upsert.return_value = {"upserted_count": 0}
    mock_module = MagicMock()
    mock_module.GrpcChannel.return_value = mock_channel
    with patch.dict("sys.modules", {"pinecone._grpc": mock_module}):
        return GrpcIndex(host=INDEX_HOST, api_key="test-key")


# ---------------------------------------------------------------------------
# Sync Index — per-call timeout forwarded to httpx
# ---------------------------------------------------------------------------


class TestIndexQueryAcceptsPerCallTimeout:
    """Index.query passes per-call timeout through to the httpx client."""

    @respx.mock
    def test_index_query_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/query").mock(
            return_value=httpx.Response(200, json=_QUERY_RESPONSE)
        )
        idx = _make_index()
        idx.query(top_k=1, vector=[0.1, 0.2, 0.3], timeout=5.0)

        assert route.called
        assert _request_timeout(route) == 5.0

    @respx.mock
    def test_index_query_default_timeout_when_none(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/query").mock(
            return_value=httpx.Response(200, json=_QUERY_RESPONSE)
        )
        idx = _make_index()
        idx.query(top_k=1, vector=[0.1, 0.2, 0.3])  # no timeout arg — uses default
        assert route.called
        assert _request_timeout(route) == _DEFAULT_TIMEOUT

    @respx.mock
    def test_index_upsert_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/upsert").mock(
            return_value=httpx.Response(200, json={"upsertedCount": 1})
        )
        idx = _make_index()
        idx.upsert(vectors=[("v1", [0.1, 0.2])], timeout=10.0)
        assert route.called
        assert _request_timeout(route) == 10.0

    @respx.mock
    def test_index_fetch_accepts_per_call_timeout(self) -> None:
        route = respx.get(f"{INDEX_HOST_HTTPS}/vectors/fetch").mock(
            return_value=httpx.Response(200, json={"vectors": {}, "namespace": ""})
        )
        idx = _make_index()
        idx.fetch(ids=["v1"], timeout=3.0)
        assert route.called
        assert _request_timeout(route) == 3.0

    @respx.mock
    def test_index_delete_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/delete").mock(
            return_value=httpx.Response(200, json={})
        )
        idx = _make_index()
        idx.delete(ids=["v1"], timeout=2.0)
        assert route.called
        assert _request_timeout(route) == 2.0

    @respx.mock
    def test_index_update_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/update").mock(
            return_value=httpx.Response(200, json={})
        )
        idx = _make_index()
        idx.update(id="v1", values=[0.1, 0.2], timeout=4.0)
        assert route.called
        assert _request_timeout(route) == 4.0

    @respx.mock
    def test_index_describe_index_stats_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/describe_index_stats").mock(
            return_value=httpx.Response(
                200,
                json={
                    "namespaces": {},
                    "dimension": 3,
                    "totalVectorCount": 0,
                    "indexFullness": 0.0,
                },
            )
        )
        idx = _make_index()
        idx.describe_index_stats(timeout=6.0)
        assert route.called
        assert _request_timeout(route) == 6.0

    @respx.mock
    def test_index_list_paginated_accepts_per_call_timeout(self) -> None:
        route = respx.get(f"{INDEX_HOST_HTTPS}/vectors/list").mock(
            return_value=httpx.Response(
                200, json={"vectors": [], "namespace": "", "usage": {"readUnits": 1}}
            )
        )
        idx = _make_index()
        idx.list_paginated(timeout=7.0)
        assert route.called
        assert _request_timeout(route) == 7.0

    @respx.mock
    def test_index_query_namespaces_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/query").mock(
            return_value=httpx.Response(200, json=_QUERY_RESPONSE)
        )
        idx = _make_index()
        idx.query_namespaces(
            vector=[0.1, 0.2, 0.3],
            namespaces=["ns1"],
            metric="cosine",
            timeout=5.0,
        )
        assert route.called
        assert _request_timeout(route) == 5.0

    @respx.mock
    def test_index_fetch_by_metadata_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/fetch_by_metadata").mock(
            return_value=httpx.Response(
                200, json={"vectors": {}, "namespace": "", "usage": {"readUnits": 1}}
            )
        )
        idx = _make_index()
        idx.fetch_by_metadata(filter={"genre": {"$eq": "comedy"}}, timeout=3.0)
        assert route.called
        assert _request_timeout(route) == 3.0

    @respx.mock
    def test_index_delete_namespace_accepts_per_call_timeout(self) -> None:
        route = respx.delete(f"{INDEX_HOST_HTTPS}/namespaces/old-ns").mock(
            return_value=httpx.Response(200, json={})
        )
        idx = _make_index()
        idx.delete_namespace(name="old-ns", timeout=2.0)
        assert route.called
        assert _request_timeout(route) == 2.0

    @respx.mock
    def test_index_query_namespaces_default_timeout_when_none(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/query").mock(
            return_value=httpx.Response(200, json=_QUERY_RESPONSE)
        )
        idx = _make_index()
        idx.query_namespaces(
            vector=[0.1, 0.2, 0.3],
            namespaces=["ns1"],
            metric="cosine",
        )
        assert route.called
        assert _request_timeout(route) == _DEFAULT_TIMEOUT

    @respx.mock
    def test_index_fetch_by_metadata_default_timeout_when_none(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/fetch_by_metadata").mock(
            return_value=httpx.Response(
                200, json={"vectors": {}, "namespace": "", "usage": {"readUnits": 1}}
            )
        )
        idx = _make_index()
        idx.fetch_by_metadata(filter={"genre": {"$eq": "comedy"}})
        assert route.called
        assert _request_timeout(route) == _DEFAULT_TIMEOUT

    @respx.mock
    def test_index_delete_namespace_default_timeout_when_none(self) -> None:
        route = respx.delete(f"{INDEX_HOST_HTTPS}/namespaces/old-ns").mock(
            return_value=httpx.Response(200, json={})
        )
        idx = _make_index()
        idx.delete_namespace(name="old-ns")
        assert route.called
        assert _request_timeout(route) == _DEFAULT_TIMEOUT


# ---------------------------------------------------------------------------
# Async Index — per-call timeout forwarded
# ---------------------------------------------------------------------------


class TestAsyncIndexQueryAcceptsPerCallTimeout:
    """AsyncIndex.query passes per-call timeout through to the async httpx client."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_query_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/query").mock(
            return_value=httpx.Response(200, json=_QUERY_RESPONSE)
        )
        idx = _make_async_index()
        await idx.query(top_k=1, vector=[0.1, 0.2, 0.3], timeout=5.0)
        assert route.called
        assert _request_timeout(route) == 5.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_upsert_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/upsert").mock(
            return_value=httpx.Response(200, json={"upsertedCount": 1})
        )
        idx = _make_async_index()
        await idx.upsert(vectors=[("v1", [0.1, 0.2])], timeout=10.0)
        assert route.called
        assert _request_timeout(route) == 10.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_fetch_accepts_per_call_timeout(self) -> None:
        route = respx.get(f"{INDEX_HOST_HTTPS}/vectors/fetch").mock(
            return_value=httpx.Response(200, json={"vectors": {}, "namespace": ""})
        )
        idx = _make_async_index()
        await idx.fetch(ids=["v1"], timeout=3.0)
        assert route.called
        assert _request_timeout(route) == 3.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_describe_index_stats_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/describe_index_stats").mock(
            return_value=httpx.Response(
                200,
                json={
                    "namespaces": {},
                    "dimension": 3,
                    "totalVectorCount": 0,
                    "indexFullness": 0.0,
                },
            )
        )
        idx = _make_async_index()
        await idx.describe_index_stats(timeout=6.0)
        assert route.called
        assert _request_timeout(route) == 6.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_query_namespaces_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/query").mock(
            return_value=httpx.Response(200, json=_QUERY_RESPONSE)
        )
        idx = _make_async_index()
        await idx.query_namespaces(
            vector=[0.1, 0.2, 0.3],
            namespaces=["ns1"],
            metric="cosine",
            timeout=5.0,
        )
        assert route.called
        assert _request_timeout(route) == 5.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_fetch_by_metadata_accepts_per_call_timeout(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/fetch_by_metadata").mock(
            return_value=httpx.Response(
                200, json={"vectors": {}, "namespace": "", "usage": {"readUnits": 1}}
            )
        )
        idx = _make_async_index()
        await idx.fetch_by_metadata(filter={"genre": {"$eq": "comedy"}}, timeout=3.0)
        assert route.called
        assert _request_timeout(route) == 3.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_delete_namespace_accepts_per_call_timeout(self) -> None:
        route = respx.delete(f"{INDEX_HOST_HTTPS}/namespaces/old-ns").mock(
            return_value=httpx.Response(200, json={})
        )
        idx = _make_async_index()
        await idx.delete_namespace(name="old-ns", timeout=2.0)
        assert route.called
        assert _request_timeout(route) == 2.0

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_query_namespaces_default_timeout_when_none(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/query").mock(
            return_value=httpx.Response(200, json=_QUERY_RESPONSE)
        )
        idx = _make_async_index()
        await idx.query_namespaces(
            vector=[0.1, 0.2, 0.3],
            namespaces=["ns1"],
            metric="cosine",
        )
        assert route.called
        assert _request_timeout(route) == _DEFAULT_TIMEOUT

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_fetch_by_metadata_default_timeout_when_none(self) -> None:
        route = respx.post(f"{INDEX_HOST_HTTPS}/vectors/fetch_by_metadata").mock(
            return_value=httpx.Response(
                200, json={"vectors": {}, "namespace": "", "usage": {"readUnits": 1}}
            )
        )
        idx = _make_async_index()
        await idx.fetch_by_metadata(filter={"genre": {"$eq": "comedy"}})
        assert route.called
        assert _request_timeout(route) == _DEFAULT_TIMEOUT

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_delete_namespace_default_timeout_when_none(self) -> None:
        route = respx.delete(f"{INDEX_HOST_HTTPS}/namespaces/old-ns").mock(
            return_value=httpx.Response(200, json={})
        )
        idx = _make_async_index()
        await idx.delete_namespace(name="old-ns")
        assert route.called
        assert _request_timeout(route) == _DEFAULT_TIMEOUT


# ---------------------------------------------------------------------------
# GrpcIndex — existing timeout behavior unchanged
# ---------------------------------------------------------------------------


class TestGrpcIndexQueryAcceptsPerCallTimeout:
    """GrpcIndex.query still accepts and forwards timeout (unchanged behavior)."""

    def test_grpc_index_query_accepts_per_call_timeout(self) -> None:
        mock_channel = MagicMock()
        mock_channel.query.return_value = {"matches": [], "namespace": ""}
        mock_module = MagicMock()
        mock_module.GrpcChannel.return_value = mock_channel
        with patch.dict("sys.modules", {"pinecone._grpc": mock_module}):
            idx = GrpcIndex(host=INDEX_HOST, api_key="test-key")
            idx.query(top_k=1, vector=[0.1, 0.2, 0.3], timeout=5.0)
        mock_channel.query.assert_called_once()
        call_kwargs = mock_channel.query.call_args.kwargs
        assert call_kwargs.get("timeout_s") == 5.0

    def test_grpc_index_query_none_timeout(self) -> None:
        mock_channel = MagicMock()
        mock_channel.query.return_value = {"matches": [], "namespace": ""}
        mock_module = MagicMock()
        mock_module.GrpcChannel.return_value = mock_channel
        with patch.dict("sys.modules", {"pinecone._grpc": mock_module}):
            idx = GrpcIndex(host=INDEX_HOST, api_key="test-key")
            idx.query(top_k=1, vector=[0.1, 0.2, 0.3])
        call_kwargs = mock_channel.query.call_args.kwargs
        assert call_kwargs.get("timeout_s") is None


# ---------------------------------------------------------------------------
# Namespace methods — per-call timeout forwarded, sync and async
# ---------------------------------------------------------------------------

_NS_DESCRIPTION = make_namespace_description_response(name="ns1")
_NS_LIST = {"namespaces": [_NS_DESCRIPTION], "total_count": 1}

# (method, kwargs, http method, path, response body)
_NAMESPACE_CALLS = [
    ("create_namespace", {"name": "ns1"}, "POST", "/namespaces", _NS_DESCRIPTION),
    ("describe_namespace", {"name": "ns1"}, "GET", "/namespaces/ns1", _NS_DESCRIPTION),
    ("list_namespaces_paginated", {}, "GET", "/namespaces", _NS_LIST),
    ("list_namespaces", {}, "GET", "/namespaces", _NS_LIST),
]
_NAMESPACE_IDS = [c[0] for c in _NAMESPACE_CALLS]


def _call_sync(idx: Index, method: str, kwargs: dict[str, object]) -> None:
    result = getattr(idx, method)(**kwargs)
    if method == "list_namespaces":
        list(result)


async def _call_async(idx: AsyncIndex, method: str, kwargs: dict[str, object]) -> None:
    result = getattr(idx, method)(**kwargs)
    if method == "list_namespaces":
        _ = [page async for page in result]
    else:
        await result


class TestNamespaceMethodsAcceptPerCallTimeout:
    @pytest.mark.parametrize(
        ("method", "kwargs", "http_method", "path", "body"), _NAMESPACE_CALLS, ids=_NAMESPACE_IDS
    )
    @pytest.mark.parametrize(("timeout", "expected"), [(4.0, 4.0), (None, _DEFAULT_TIMEOUT)])
    @respx.mock
    def test_index_namespace_timeout(
        self,
        method: str,
        kwargs: dict[str, object],
        http_method: str,
        path: str,
        body: dict[str, object],
        timeout: float | None,
        expected: float,
    ) -> None:
        route = respx.route(method=http_method, url=f"{INDEX_HOST_HTTPS}{path}").mock(
            return_value=httpx.Response(200, json=body)
        )
        _call_sync(_make_index(), method, {**kwargs, "timeout": timeout})
        assert route.call_count == 1
        assert _request_timeout(route) == expected

    @pytest.mark.parametrize(
        ("method", "kwargs", "http_method", "path", "body"), _NAMESPACE_CALLS, ids=_NAMESPACE_IDS
    )
    @pytest.mark.parametrize(("timeout", "expected"), [(4.0, 4.0), (None, _DEFAULT_TIMEOUT)])
    @respx.mock
    @pytest.mark.asyncio
    async def test_async_index_namespace_timeout(
        self,
        method: str,
        kwargs: dict[str, object],
        http_method: str,
        path: str,
        body: dict[str, object],
        timeout: float | None,
        expected: float,
    ) -> None:
        route = respx.route(method=http_method, url=f"{INDEX_HOST_HTTPS}{path}").mock(
            return_value=httpx.Response(200, json=body)
        )
        await _call_async(_make_async_index(), method, {**kwargs, "timeout": timeout})
        assert route.call_count == 1
        assert _request_timeout(route) == expected

    @respx.mock
    def test_list_namespaces_applies_timeout_to_every_page(self) -> None:
        first = {**_NS_LIST, "pagination": {"next": "tok-2"}}
        route = respx.get(f"{INDEX_HOST_HTTPS}/namespaces").mock(
            side_effect=[httpx.Response(200, json=first), httpx.Response(200, json=_NS_LIST)]
        )
        pages = list(_make_index().list_namespaces(timeout=7.0))
        assert len(pages) == 2
        assert [c.request.extensions["timeout"]["read"] for c in route.calls] == [7.0, 7.0]

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_list_namespaces_applies_timeout_to_every_page(self) -> None:
        first = {**_NS_LIST, "pagination": {"next": "tok-2"}}
        route = respx.get(f"{INDEX_HOST_HTTPS}/namespaces").mock(
            side_effect=[httpx.Response(200, json=first), httpx.Response(200, json=_NS_LIST)]
        )
        pages = [p async for p in _make_async_index().list_namespaces(timeout=7.0)]
        assert len(pages) == 2
        assert [c.request.extensions["timeout"]["read"] for c in route.calls] == [7.0, 7.0]


_IMPORT = {
    "id": "101",
    "uri": "s3://acme-exports/articles/",
    "status": "Completed",
    "createdAt": "2026-01-01T00:00:00Z",
}
_IMPORT_LIST = {"data": [_IMPORT]}

_IMPORT_CALLS = [
    ("start_import", {"uri": "s3://acme-exports/articles/"}, "POST", "", {"id": "101"}),
    ("describe_import", {"id": "101"}, "GET", "/101", _IMPORT),
    ("cancel_import", {"id": "101"}, "DELETE", "/101", {}),
    ("list_imports", {}, "GET", "", _IMPORT_LIST),
    ("list_imports_paginated", {}, "GET", "", _IMPORT_LIST),
]


@pytest.mark.parametrize(
    ("client", "default"),
    [("Index", _DEFAULT_TIMEOUT), ("AsyncIndex", _DEFAULT_TIMEOUT), ("GrpcIndex", 20.0)],
)
@pytest.mark.parametrize(
    ("method", "kwargs", "http_method", "path", "body"),
    _IMPORT_CALLS,
    ids=[call[0] for call in _IMPORT_CALLS],
)
@pytest.mark.parametrize("timeout", [4.0, None])
@respx.mock
@pytest.mark.asyncio
async def test_import_timeout_reaches_the_request(
    client: str,
    default: float,
    method: str,
    kwargs: dict[str, object],
    http_method: str,
    path: str,
    body: dict[str, object],
    timeout: float | None,
) -> None:
    route = respx.route(method=http_method, url=f"{INDEX_HOST_HTTPS}/bulk/imports{path}").mock(
        return_value=httpx.Response(200, json=body)
    )
    make: dict[str, Any] = {
        "Index": _make_index,
        "AsyncIndex": _make_async_index,
        "GrpcIndex": _make_grpc_index,
    }
    result = getattr(make[client](), method)(**kwargs, timeout=timeout)
    if inspect.isawaitable(result):
        await result
    elif isinstance(result, AsyncIterator):
        _ = [item async for item in result]
    elif isinstance(result, Iterator):
        list(result)
    assert route.call_count == 1
    assert _request_timeout(route) == (timeout or default)


@respx.mock
def test_list_imports_applies_timeout_to_every_page() -> None:
    first = {**_IMPORT_LIST, "pagination": {"next": "tok-2"}}
    route = respx.get(f"{INDEX_HOST_HTTPS}/bulk/imports").mock(
        side_effect=[httpx.Response(200, json=first), httpx.Response(200, json=_IMPORT_LIST)]
    )
    assert len(list(_make_index().list_imports(timeout=7.0))) == 2
    assert [c.request.extensions["timeout"]["read"] for c in route.calls] == [7.0, 7.0]


@respx.mock
@pytest.mark.asyncio
async def test_async_list_imports_applies_timeout_to_every_page() -> None:
    first = {**_IMPORT_LIST, "pagination": {"next": "tok-2"}}
    route = respx.get(f"{INDEX_HOST_HTTPS}/bulk/imports").mock(
        side_effect=[httpx.Response(200, json=first), httpx.Response(200, json=_IMPORT_LIST)]
    )
    assert len([imp async for imp in _make_async_index().list_imports(timeout=7.0)]) == 2
    assert [c.request.extensions["timeout"]["read"] for c in route.calls] == [7.0, 7.0]
