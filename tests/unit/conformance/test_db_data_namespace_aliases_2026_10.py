"""2026-10 conformance for the five namespace alias HTTP operations.

Each operation is claimed through :class:`Index` and again through
:class:`AsyncIndex`, as the carried-over db_data operations are, because the
version header has to appear on the wire for both. The gRPC arm of the same five
operations is claimed on a real channel in
``test_db_data_namespace_aliases_grpc_2026_10.py``.

The alias name is percent-encoded into the path, so the fixtures use a name
with a character that must be escaped, and the template match proves the
encoded segment still addresses ``/namespace-aliases/{alias_name}``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx
from typing_extensions import assert_type

from pinecone.async_client.async_index import AsyncIndex
from pinecone.index import Index
from pinecone.models.namespaces.models import (
    ListNamespaceAliasesResponse,
    NamespaceAliasDescription,
)
from tests.unit.conformance import api_op

INDEX_HOST = "conformance-index-abc123.svc.us-east-1-aws.pinecone.io"
BASE_URL = f"https://{INDEX_HOST}"
ALIAS = "films:live"
ALIAS_URL = f"{BASE_URL}/namespace-aliases/films%3Alive"

ALIAS_DESCRIPTION: dict[str, Any] = {
    "name": ALIAS,
    "target_namespace": "films-2026-09",
    "created_at": "2026-09-01T12:00:00Z",
    "updated_at": "2026-09-01T12:00:00Z",
}
REPOINTED: dict[str, Any] = {
    **ALIAS_DESCRIPTION,
    "target_namespace": "films-2026-10",
    "updated_at": "2026-10-01T09:30:00.123456Z",
}
LIST_ALIASES: dict[str, Any] = {
    "namespace_aliases": [ALIAS_DESCRIPTION],
    "pagination": {"next": "page-2"},
    "total_count": 3,
}


@pytest.fixture
def index() -> Iterator[Index]:
    client = Index(host=INDEX_HOST, api_key="conformance-key")
    yield client
    client.close()


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=INDEX_HOST, api_key="conformance-key")
    yield client
    await client.close()


def _conforms(
    claim: Any,
    route: respx.Route,
    model: type,
    payload: dict[str, Any],
    optional_absent: list[str] | None = None,
) -> None:
    request = route.calls.last.request
    claim.assert_request(request)
    claim.assert_api_version(request)
    claim.assert_roundtrip(model, payload, optional_absent=optional_absent or [])


def _conforms_bodyless(claim: Any, route: respx.Route, returned: Any) -> None:
    request = route.calls.last.request
    claim.assert_request(request)
    claim.assert_api_version(request)
    claim.assert_no_response_body(returned)


@api_op("db_data:createNamespaceAlias")
def test_create_namespace_alias(claim: Any, index: Index, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(f"{BASE_URL}/namespace-aliases").mock(
        return_value=httpx.Response(200, json=ALIAS_DESCRIPTION)
    )
    alias = index.namespace_aliases.create(name=ALIAS, target_namespace="films-2026-09")
    assert alias.target_namespace == "films-2026-09"
    assert (
        route.calls.last.request.read()
        == b'{"name":"films:live","target_namespace":"films-2026-09"}'
    )
    _conforms(claim, route, NamespaceAliasDescription, ALIAS_DESCRIPTION)


@api_op("db_data:createNamespaceAlias")
@pytest.mark.anyio
async def test_async_create_namespace_alias(
    claim: Any, async_index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{BASE_URL}/namespace-aliases").mock(
        return_value=httpx.Response(200, json=ALIAS_DESCRIPTION)
    )
    alias = await async_index.namespace_aliases.create(name=ALIAS, target_namespace="films-2026-09")
    assert alias.target_namespace == "films-2026-09"
    _conforms(claim, route, NamespaceAliasDescription, ALIAS_DESCRIPTION)


@api_op("db_data:describeNamespaceAlias")
def test_describe_namespace_alias(claim: Any, index: Index, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.get(ALIAS_URL).mock(return_value=httpx.Response(200, json=ALIAS_DESCRIPTION))
    assert index.namespace_aliases.describe(name=ALIAS).name == ALIAS
    _conforms(claim, route, NamespaceAliasDescription, ALIAS_DESCRIPTION)


@api_op("db_data:describeNamespaceAlias")
@pytest.mark.anyio
async def test_async_describe_namespace_alias(
    claim: Any, async_index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.get(ALIAS_URL).mock(return_value=httpx.Response(200, json=ALIAS_DESCRIPTION))
    assert (await async_index.namespace_aliases.describe(name=ALIAS)).name == ALIAS
    _conforms(claim, route, NamespaceAliasDescription, ALIAS_DESCRIPTION)


@api_op("db_data:repointNamespaceAlias")
def test_repoint_namespace_alias(claim: Any, index: Index, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.patch(ALIAS_URL).mock(return_value=httpx.Response(200, json=REPOINTED))
    alias = index.namespace_aliases.update(name=ALIAS, target_namespace="films-2026-10")
    assert (alias.target_namespace, alias.updated_at) == (
        "films-2026-10",
        "2026-10-01T09:30:00.123456Z",
    )
    assert route.calls.last.request.read() == b'{"target_namespace":"films-2026-10"}'
    _conforms(claim, route, NamespaceAliasDescription, REPOINTED)


@api_op("db_data:repointNamespaceAlias")
@pytest.mark.anyio
async def test_async_repoint_namespace_alias(
    claim: Any, async_index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.patch(ALIAS_URL).mock(return_value=httpx.Response(200, json=REPOINTED))
    alias = await async_index.namespace_aliases.update(name=ALIAS, target_namespace="films-2026-10")
    assert alias.target_namespace == "films-2026-10"
    _conforms(claim, route, NamespaceAliasDescription, REPOINTED)


@api_op("db_data:deleteNamespaceAlias")
def test_delete_namespace_alias(claim: Any, index: Index, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.delete(ALIAS_URL).mock(return_value=httpx.Response(200, json={}))
    _conforms_bodyless(claim, route, assert_type(index.namespace_aliases.delete(name=ALIAS), None))


@api_op("db_data:deleteNamespaceAlias")
@pytest.mark.anyio
async def test_async_delete_namespace_alias(
    claim: Any, async_index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.delete(ALIAS_URL).mock(return_value=httpx.Response(200, json={}))
    _conforms_bodyless(
        claim, route, assert_type(await async_index.namespace_aliases.delete(name=ALIAS), None)
    )


@api_op("db_data:listNamespaceAliases")
def test_list_namespace_aliases(claim: Any, index: Index, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.get(f"{BASE_URL}/namespace-aliases").mock(
        return_value=httpx.Response(200, json=LIST_ALIASES)
    )
    page = index.namespace_aliases.list_paginated(
        prefix="films", target_namespace="films-2026-09", limit=1
    )
    assert ([a.name for a in page], page.total_count) == ([ALIAS], 3)
    assert page.pagination is not None and page.pagination.next == "page-2"
    assert dict(route.calls.last.request.url.params) == {
        "prefix": "films",
        "target_namespace": "films-2026-09",
        "limit": "1",
    }
    _conforms(claim, route, ListNamespaceAliasesResponse, LIST_ALIASES, ["pagination"])


@api_op("db_data:listNamespaceAliases")
@pytest.mark.anyio
async def test_async_list_namespace_aliases(
    claim: Any, async_index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.get(f"{BASE_URL}/namespace-aliases").mock(
        return_value=httpx.Response(200, json=LIST_ALIASES)
    )
    page = await async_index.namespace_aliases.list_paginated(pagination_token="page-1")
    assert page.total_count == 3
    assert dict(route.calls.last.request.url.params) == {"paginationToken": "page-1"}
    _conforms(claim, route, ListNamespaceAliasesResponse, LIST_ALIASES, ["pagination"])
