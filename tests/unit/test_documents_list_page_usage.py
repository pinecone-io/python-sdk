"""Each ``documents.list`` page exposes the usage its response carried."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone.async_client.async_index import AsyncIndex
from pinecone.index import Index
from pinecone.models.documents.responses import DocumentListUsage
from pinecone.models.pagination import AsyncPaginator, Page, Paginator

INDEX_HOST = "documents-index-abc123.svc.us-east-1-aws.pinecone.io"
LIST_URL = f"https://{INDEX_HOST}/namespaces/articles-en/documents/list"

PAGES: list[dict[str, Any]] = [
    {
        "documents": [{"_id": "doc-1"}, {"_id": "doc-2"}],
        "namespace": "articles-en",
        "usage": {"read_units": 1, "egress_bytes": 68},
        "pagination": {"next": "page-2"},
    },
    {
        "documents": [{"_id": "doc-3"}],
        "namespace": "articles-en",
        "usage": {"read_units": 1, "egress_bytes": 14},
    },
]
EXPECTED = [
    DocumentListUsage(read_units=1, egress_bytes=68),
    DocumentListUsage(read_units=1, egress_bytes=14),
]


@pytest.fixture
def index() -> Iterator[Index]:
    client = Index(host=INDEX_HOST, api_key="test-key")
    yield client
    client.close()


def _mock_pages() -> None:
    respx.post(LIST_URL).mock(side_effect=[httpx.Response(200, json=body) for body in PAGES])


@respx.mock
def test_each_page_carries_its_usage(index: Index) -> None:
    _mock_pages()
    pages = list(index.documents.list(namespace="articles-en").pages())
    assert [page.usage for page in pages] == EXPECTED


@respx.mock
def test_a_page_without_egress_bytes_reads_none(index: Index) -> None:
    respx.post(LIST_URL).mock(
        return_value=httpx.Response(
            200, json={"documents": [], "namespace": "articles-en", "usage": {"read_units": 1}}
        )
    )
    page = next(index.documents.list(namespace="articles-en").pages())
    assert page.usage == DocumentListUsage(read_units=1)


@respx.mock
@pytest.mark.asyncio
async def test_async_each_page_carries_its_usage() -> None:
    _mock_pages()
    async with AsyncIndex(host=INDEX_HOST, api_key="test-key") as index:
        pages = [page async for page in index.documents.list(namespace="articles-en").pages()]
    assert [page.usage for page in pages] == EXPECTED


def test_a_page_truncated_by_limit_keeps_its_usage() -> None:
    usage = DocumentListUsage(read_units=1, egress_bytes=68)
    paginator = Paginator(
        fetch_page=lambda _token: Page(items=[1, 2, 3], pagination_token="next", usage=usage),
        limit=2,
    )
    (page,) = list(paginator.pages())
    assert page.items == [1, 2]
    assert page.usage is usage


@pytest.mark.asyncio
async def test_async_a_page_truncated_by_limit_keeps_its_usage() -> None:
    usage = DocumentListUsage(read_units=1, egress_bytes=68)

    async def fetch_page(_token: str | None) -> Page[int]:
        return Page(items=[1, 2, 3], pagination_token="next", usage=usage)

    pages = [page async for page in AsyncPaginator(fetch_page=fetch_page, limit=2).pages()]
    assert [(page.items, page.usage) for page in pages] == [([1, 2], usage)]


def test_a_listing_without_per_page_usage_reads_none() -> None:
    page = Page(items=[1], pagination_token=None)
    assert page.usage is None
    assert repr(page) == "Page(items=[1], pagination_token=None)"
