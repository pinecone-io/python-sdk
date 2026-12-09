"""A ``documents`` argument that is not a list raises ``PineconeTypeError``, sync and async (#860)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone import PineconeTypeError
from pinecone.async_client.async_index import AsyncIndex
from pinecone.index import Index
from pinecone.models.documents.document import DocumentRecord, UpdateDocumentRecord

HOST = "input-type-abc123.svc.us-east-1-aws.pinecone.io"
NS = "articles-en"

_CALLS: list[tuple[str, dict[str, Any], str]] = [
    (
        "upsert",
        {"namespace": NS, "documents": DocumentRecord(_id="a", title="Rome")},
        "documents must be a list of documents, got DocumentRecord",
    ),
    (
        "upsert",
        {"namespace": NS, "documents": {"_id": "a", "title": "Rome"}},
        "documents must be a list of documents, got dict",
    ),
    (
        "upsert",
        {"namespace": NS, "documents": "a"},
        "documents must be a list of documents, got str",
    ),
    (
        "batch_upsert",
        {"namespace": NS, "documents": b"a"},
        "documents must be a list of documents, got bytes",
    ),
    (
        "update",
        {"namespace": NS, "documents": {"_id": "a", "title": "Rome"}},
        "documents must be a list of documents, got dict",
    ),
    (
        "update",
        {"namespace": NS, "documents": UpdateDocumentRecord(_id="a", title="Rome")},
        "documents must be a list of documents, got UpdateDocumentRecord",
    ),
]
_IDS = [
    "upsert-record",
    "upsert-dict",
    "upsert-str",
    "batch-upsert-bytes",
    "update-dict",
    "update-record",
]


@pytest.fixture
def sync_index() -> Iterator[Index]:
    client = Index(host=HOST, api_key="k")
    yield client
    client.close()


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=HOST, api_key="k")
    yield client
    await client.close()


@pytest.mark.parametrize(("method", "kwargs", "message"), _CALLS, ids=_IDS)
@respx.mock
def test_sync_non_list_documents_is_a_pinecone_type_error(
    method: str, kwargs: dict[str, Any], message: str, sync_index: Index
) -> None:
    route = respx.route().mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(PineconeTypeError, match=message):
        getattr(sync_index.documents, method)(**kwargs)
    assert not route.called


@pytest.mark.parametrize(("method", "kwargs", "message"), _CALLS, ids=_IDS)
@respx.mock
async def test_async_non_list_documents_is_a_pinecone_type_error(
    method: str, kwargs: dict[str, Any], message: str, async_index: AsyncIndex
) -> None:
    route = respx.route().mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(PineconeTypeError, match=message):
        await getattr(async_index.documents, method)(**kwargs)
    assert not route.called
