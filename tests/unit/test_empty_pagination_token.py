"""An empty ``next`` cursor ends a paged walk instead of requesting forever."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import msgspec
import pytest
import respx

from pinecone import AsyncIndex, Index
from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import ADMIN_API_VERSION
from pinecone._internal.http_client import HTTPClient
from pinecone.admin.invites import Invites
from pinecone.admin.role_bindings import RoleBindings
from pinecone.admin.service_accounts import ServiceAccounts
from pinecone.admin.users import Users
from pinecone.models.admin.pagination import PaginationResponse
from pinecone.models.assistant.list import ListAssistantsResponse
from pinecone.models.pagination import AsyncPaginator, Page, Paginator
from pinecone.models.vectors.responses import Pagination

HOST = "https://test-index-abc1234.svc.us-east1-gcp.pinecone.io"
ADMIN = "https://api.test.pinecone.io"
EMPTY_NEXT = {"pagination": {"next": ""}}


def _capped(body: dict[str, Any]) -> Callable[[httpx.Request], httpx.Response]:
    calls = {"n": 0}

    def respond(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] > 2:
            raise AssertionError("pagination did not stop on an empty next token")
        return httpx.Response(200, json=body)

    return respond


def test_page_reads_empty_token_as_last_page() -> None:
    page: Page[int] = Page(items=[1], pagination_token="")
    assert page.pagination_token is None
    assert page.has_more is False


def test_pagination_structs_read_empty_next_as_none() -> None:
    assert Pagination(next="").next is None
    assert msgspec.json.decode(b'{"next": ""}', type=Pagination).next is None
    assert msgspec.json.decode(b'{"next": ""}', type=PaginationResponse).next is None
    assert msgspec.json.decode(b'{"next": "tok"}', type=Pagination).next == "tok"


def test_assistant_list_reads_empty_next_as_none() -> None:
    page = msgspec.json.decode(
        b'{"assistants": [], "pagination": {"next": ""}}', type=ListAssistantsResponse
    )
    assert page.next is None


def test_paginator_stops_on_empty_token_from_fetch() -> None:
    pages = [Page(items=[1], pagination_token="p2"), Page(items=[2], pagination_token=None)]
    pages[1].pagination_token = ""
    paginator: Paginator[int] = Paginator(fetch_page=lambda _t: pages.pop(0))
    assert list(paginator) == [1, 2]
    assert paginator.pagination_token is None


async def test_async_paginator_stops_on_empty_token_from_fetch() -> None:
    async def fetch(_token: str | None) -> Page[int]:
        return Page(items=[1], pagination_token="")

    paginator: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    assert [item async for item in paginator] == [1]


@pytest.mark.parametrize(
    ("path", "body", "walk"),
    [
        (
            "/vectors/list",
            {"vectors": [{"id": "a"}], "namespace": "ns", "usage": {"readUnits": 1}},
            lambda idx: list(idx.list(namespace="ns")),
        ),
        ("/bulk/imports", {"data": []}, lambda idx: list(idx.list_imports())),
        ("/namespaces", {"namespaces": []}, lambda idx: list(idx.list_namespaces())),
        (
            "/namespaces/ns/documents/list",
            {"documents": [], "namespace": "ns", "usage": {"read_units": 1}},
            lambda idx: list(idx.documents.list(namespace="ns")),
        ),
    ],
)
@respx.mock
def test_index_listings_stop_on_empty_next(
    path: str, body: dict[str, Any], walk: Callable[[Index], object]
) -> None:
    route = respx.route(url__startswith=f"{HOST}{path}").mock(
        side_effect=_capped({**body, **EMPTY_NEXT})
    )
    walk(Index(host=HOST, api_key="test-key"))
    assert route.call_count == 1


async def _collect(iterable: Any) -> list[Any]:
    return [item async for item in iterable]


@pytest.mark.parametrize(
    ("path", "body", "walk"),
    [
        (
            "/vectors/list",
            {"vectors": [{"id": "a"}], "namespace": "ns", "usage": {"readUnits": 1}},
            lambda idx: _collect(idx.list(namespace="ns")),
        ),
        ("/bulk/imports", {"data": []}, lambda idx: _collect(idx.list_imports())),
        ("/namespaces", {"namespaces": []}, lambda idx: _collect(idx.list_namespaces())),
        (
            "/namespaces/ns/documents/list",
            {"documents": [], "namespace": "ns", "usage": {"read_units": 1}},
            lambda idx: _collect(idx.documents.list(namespace="ns")),
        ),
    ],
)
@respx.mock
async def test_async_index_listings_stop_on_empty_next(
    path: str, body: dict[str, Any], walk: Callable[[AsyncIndex], Any]
) -> None:
    route = respx.route(url__startswith=f"{HOST}{path}").mock(
        side_effect=_capped({**body, **EMPTY_NEXT})
    )
    async with AsyncIndex(host=HOST, api_key="test-key") as idx:
        await walk(idx)
    assert route.call_count == 1


@pytest.mark.parametrize(
    ("resource", "path"),
    [
        (Users, "/admin/users"),
        (ServiceAccounts, "/admin/service-accounts"),
        (Invites, "/admin/invites"),
        (RoleBindings, "/admin/role-bindings"),
    ],
)
@respx.mock
def test_admin_listings_stop_on_empty_next(resource: Any, path: str) -> None:
    route = respx.route(url__startswith=f"{ADMIN}{path}").mock(
        side_effect=_capped({"data": [], **EMPTY_NEXT})
    )
    http = HTTPClient(PineconeConfig(api_key="test-key", host=ADMIN), ADMIN_API_VERSION)
    paginator = resource(http=http).list()
    assert list(paginator) == []
    assert paginator.pagination_token is None
    assert route.call_count == 1
