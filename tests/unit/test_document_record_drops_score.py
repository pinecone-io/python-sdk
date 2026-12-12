"""A search match's ``to_dict()`` upserts without ``_score``, sync and async (#860)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import httpx
import orjson
import pytest
import respx

from pinecone import Document
from pinecone.async_client.async_index import AsyncIndex
from pinecone.index import Index
from pinecone.models.documents.document import DocumentRecord

HOST = "drops-score-abc123.svc.us-east-1-aws.pinecone.io"
NS = "articles-en"
_MATCH = Document({"_id": "article-42", "_score": 0.87, "title": "Rome"})
_SENT = [{"_id": "article-42", "title": "Rome"}, {"_id": "b", "title": "Rome"}]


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


def test_document_record_drops_score() -> None:
    assert DocumentRecord(_MATCH.to_dict()).to_dict() == {"_id": "article-42", "title": "Rome"}


@respx.mock
def test_sync_upsert_of_a_match_sends_no_score(sync_index: Index) -> None:
    route = respx.post(f"https://{HOST}/namespaces/{NS}/documents/upsert").mock(
        return_value=httpx.Response(200, json={"upserted_count": 2})
    )
    sync_index.documents.upsert(
        namespace=NS,
        documents=[DocumentRecord(_MATCH.to_dict()), {**_MATCH.to_dict(), "_id": "b"}],
    )
    assert orjson.loads(route.calls.last.request.content)["documents"] == _SENT


@respx.mock
async def test_async_upsert_of_a_match_sends_no_score(async_index: AsyncIndex) -> None:
    route = respx.post(f"https://{HOST}/namespaces/{NS}/documents/upsert").mock(
        return_value=httpx.Response(200, json={"upserted_count": 2})
    )
    await async_index.documents.upsert(
        namespace=NS,
        documents=[DocumentRecord(_MATCH.to_dict()), {**_MATCH.to_dict(), "_id": "b"}],
    )
    assert orjson.loads(route.calls.last.request.content)["documents"] == _SENT
