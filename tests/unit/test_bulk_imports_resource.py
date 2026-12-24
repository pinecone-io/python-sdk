"""``index.bulk_imports`` on the three index clients, and the flat methods that call it."""

from __future__ import annotations

import inspect
import json
import warnings
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from pinecone import AsyncIndex, Index, RetryConfig
from pinecone.async_client.bulk_imports import AsyncBulkImports
from pinecone.client.bulk_imports import BulkImports
from pinecone.errors.exceptions import (
    PineconeConnectionError,
    PineconeTimeoutError,
    PineconeTypeError,
    PineconeValueError,
)
from pinecone.grpc import GrpcIndex
from pinecone.models.imports.model import ImportModel
from pinecone.models.pagination import AsyncPaginator, Paginator

HOST = "test-index-abc1234.svc.us-east1-gcp.pinecone.io"
URL = f"https://{HOST}/bulk/imports"
S3 = "s3://acme-exports/articles/"


def _grpc_index() -> GrpcIndex:
    module = MagicMock()
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        return GrpcIndex(host=HOST, api_key="k", retry_config=RetryConfig(max_retries=3))


CLIENTS = {
    "sync": lambda: Index(host=HOST, api_key="k"),
    "async": lambda: AsyncIndex(host=HOST, api_key="k"),
    "grpc": _grpc_index,
}


@pytest.fixture(params=CLIENTS)
def index(request: pytest.FixtureRequest) -> Any:
    return CLIENTS[request.param]()


async def _done(result: Any) -> Any:
    """Await or drain *result*, so one test body covers sync and async clients."""
    if inspect.isawaitable(result):
        return await result
    if hasattr(result, "__aiter__"):
        return [item async for item in result]
    if hasattr(result, "__iter__") and not hasattr(result, "__len__"):
        return list(result)
    return result


def _import(id: str) -> dict[str, Any]:
    return {
        "id": id,
        "uri": S3,
        "status": "InProgress",
        "createdAt": "2026-12-01T00:00:00Z",
        "percentComplete": 50.0,
        "recordsImported": 10,
    }


def _page(*ids: str, token: str | None = None) -> httpx.Response:
    body: dict[str, Any] = {"data": [_import(id) for id in ids]}
    if token is not None:
        body["pagination"] = {"next": token}
    return httpx.Response(200, json=body)


@pytest.mark.parametrize(
    ("make", "cls"),
    [
        (CLIENTS["sync"], BulkImports),
        (CLIENTS["async"], AsyncBulkImports),
        (CLIENTS["grpc"], BulkImports),
    ],
    ids=CLIENTS,
)
def test_each_client_caches_one_instance(make: Any, cls: type) -> None:
    idx = make()
    assert idx._bulk_imports is None
    assert type(idx.bulk_imports) is cls
    assert idx.bulk_imports is idx.bulk_imports
    assert repr(idx.bulk_imports) == f"{cls.__name__}()"


@respx.mock
async def test_start_sends_every_argument(index: Any) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json={"id": "7"}))
    response = await _done(
        index.bulk_imports.start(uri=S3, error_mode="CONTINUE", integration_id="int-1", timeout=5.0)
    )
    request = route.calls.last.request
    assert response.id == "7"
    assert json.loads(request.content) == {
        "uri": S3,
        "errorMode": {"onError": "continue"},
        "integrationId": "int-1",
    }
    assert request.extensions["timeout"]["read"] == 5.0


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (httpx.ReadTimeout("lost"), PineconeTimeoutError),
        (httpx.ReadError("reset"), PineconeConnectionError),
    ],
)
@respx.mock
async def test_start_does_not_retry_once_the_request_may_have_arrived(
    index: Any, failure: Exception, error: type[Exception]
) -> None:
    route = respx.post(URL).mock(side_effect=failure)
    with pytest.raises(error):
        await _done(index.bulk_imports.start(uri=S3))
    assert route.call_count == 1


@respx.mock
async def test_start_retries_a_connection_that_never_opened(index: Any) -> None:
    route = respx.post(URL).mock(
        side_effect=[httpx.ConnectError("refused"), httpx.Response(200, json={"id": "7"})]
    )
    assert (await _done(index.bulk_imports.start(uri=S3))).id == "7"
    assert route.call_count == 2


@respx.mock
async def test_the_other_methods_retry_a_lost_response(index: Any) -> None:
    route = respx.get(f"{URL}/7").mock(
        side_effect=[httpx.ReadTimeout("lost"), httpx.Response(200, json=_import("7"))]
    )
    assert (await _done(index.bulk_imports.describe(id=7))).status == "InProgress"
    assert route.call_count == 2


@respx.mock
async def test_cancel_sends_delete_and_encodes_the_id(index: Any) -> None:
    route = respx.route(method="DELETE").mock(return_value=httpx.Response(202, json={}))
    assert await _done(index.bulk_imports.cancel(id="a/b")) is None
    assert route.calls.last.request.url.raw_path == b"/bulk/imports/a%2Fb"


@pytest.mark.parametrize("method", ["describe", "cancel"])
@pytest.mark.parametrize(
    ("id", "error"),
    [("", PineconeValueError), ("x" * 1001, PineconeValueError), (1.5, PineconeTypeError)],
)
async def test_a_bad_id_is_refused_before_sending(
    index: Any, method: str, id: Any, error: type[Exception]
) -> None:
    with respx.mock(assert_all_called=False) as router:
        with pytest.raises(error):
            await _done(getattr(index.bulk_imports, method)(id=id))
        assert not router.calls


@respx.mock
async def test_list_returns_a_paginator_over_every_page(index: Any) -> None:
    route = respx.get(URL).mock(side_effect=[_page("1", "2", token="t1"), _page("3")])
    listing = index.bulk_imports.list(limit=2, timeout=4.0)
    assert isinstance(listing, (Paginator, AsyncPaginator))
    assert route.call_count == 0
    items = await _done(listing)
    assert [item.id for item in items] == ["1", "2", "3"]
    assert all(isinstance(item, ImportModel) for item in items)
    assert [dict(call.request.url.params) for call in route.calls] == [
        {"limit": "2"},
        {"limit": "2", "paginationToken": "t1"},
    ]
    assert {call.request.extensions["timeout"]["read"] for call in route.calls} == {4.0}


@respx.mock
async def test_list_paginated_returns_one_page(index: Any) -> None:
    route = respx.get(URL).mock(return_value=_page("1", token="t2"))
    page = await _done(index.bulk_imports.list_paginated(limit=1, pagination_token="t1"))
    assert [item.id for item in page] == ["1"]
    assert page.pagination.next == "t2"
    assert route.call_count == 1
    assert dict(route.calls.last.request.url.params) == {"limit": "1", "paginationToken": "t1"}


async def test_the_resource_is_keyword_only(index: Any) -> None:
    with pytest.raises(PineconeTypeError, match="keyword"):
        await _done(index.bulk_imports.describe("7"))


FORWARDS: dict[str, tuple[str, tuple[Any, ...], dict[str, Any], dict[str, Any]]] = {
    "start_import": (
        "start",
        (S3,),
        {"error_mode": "Abort", "integration_id": "int-1", "timeout": 3.0},
        {"uri": S3, "error_mode": "Abort", "integration_id": "int-1", "timeout": 3.0},
    ),
    "describe_import": ("describe", (7,), {"timeout": 3.0}, {"id": 7, "timeout": 3.0}),
    "cancel_import": ("cancel", (7,), {"timeout": 3.0}, {"id": 7, "timeout": 3.0}),
    "list_imports": (
        "list",
        (),
        {"limit": 1, "pagination_token": "t0", "timeout": 3.0},
        {"limit": 1, "pagination_token": "t0", "timeout": 3.0},
    ),
    "list_imports_paginated": (
        "list_paginated",
        (),
        {"limit": 1, "pagination_token": "t0", "timeout": 3.0},
        {"limit": 1, "pagination_token": "t0", "timeout": 3.0},
    ),
}


def _route_everything() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={"id": "7"}))
    respx.get(f"{URL}/7").mock(return_value=httpx.Response(200, json=_import("7")))
    respx.delete(f"{URL}/7").mock(return_value=httpx.Response(202, json={}))
    respx.get(URL, params={"paginationToken": "t1"}).mock(return_value=_page("2"))
    respx.get(URL).mock(return_value=_page("1", token="t1"))


def _sent() -> list[tuple[str, bytes, bytes, Any]]:
    requests = [call.request for call in respx.calls]
    return [(r.method, r.url.raw_path, r.content, r.extensions.get("timeout")) for r in requests]


@pytest.mark.parametrize("flat", FORWARDS)
@respx.mock
async def test_a_flat_method_sends_what_the_resource_sends(index: Any, flat: str) -> None:
    new, args, kwargs, new_kwargs = FORWARDS[flat]
    _route_everything()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        old_result = await _done(getattr(index, flat)(*args, **kwargs))
    old_sent = _sent()
    new_result = await _done(getattr(index.bulk_imports, new)(**new_kwargs))
    assert old_sent
    assert _sent() == old_sent * 2
    assert repr(old_result) == repr(new_result)


_LISTING = (
    "(self, *, limit: 'int | None' = None, pagination_token: 'str | None' = None, "
    "timeout: 'float | None' = None) -> "
)
SIGNATURES = {
    "start_import": "(self, uri: 'str', *, error_mode: 'str | None' = None, "
    "integration_id: 'str | None' = None, timeout: 'float | None' = None) "
    "-> 'StartImportResponse'",
    "describe_import": "(self, id: 'str | int', *, timeout: 'float | None' = None) "
    "-> 'ImportModel'",
    "cancel_import": "(self, id: 'str | int', *, timeout: 'float | None' = None) -> 'None'",
    "list_imports": f"{_LISTING}'Iterator[ImportModel]'",
    "list_imports_paginated": f"{_LISTING}'ImportList'",
}


@pytest.mark.parametrize("cls", [Index, AsyncIndex, GrpcIndex])
class TestFlatMethodShape:
    @pytest.mark.parametrize("flat", SIGNATURES)
    def test_signature_is_unchanged(self, cls: type, flat: str) -> None:
        signature = str(inspect.signature(getattr(cls, flat)))
        assert signature.replace("AsyncIterator", "Iterator") == SIGNATURES[flat]

    def test_list_imports_is_still_a_generator(self, cls: type) -> None:
        function = inspect.unwrap(cls.list_imports)  # type: ignore[attr-defined]
        assert inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function)

    @pytest.mark.parametrize("flat", FORWARDS)
    def test_docstring_points_to_the_new_name(self, cls: type, flat: str) -> None:
        doc = inspect.getdoc(getattr(cls, flat)) or ""
        assert ".. deprecated:: 11.2.0" in doc
        assert f"index.bulk_imports.{FORWARDS[flat][0]}()" in doc
