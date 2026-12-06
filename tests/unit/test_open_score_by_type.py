"""A documents ``score_by`` clause of a type the SDK does not list reaches the wire as given.

The spec's clause types are open, so the server, not the SDK, decides whether a
clause type it added after this release is valid.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from pinecone import Index, PineconeTypeError
from pinecone.async_client.async_index import AsyncIndex

INDEX_HOST = "test-index-abc123.svc.pinecone.io"

SEARCH_URL = f"https://{INDEX_HOST}/namespaces/ns/documents/search"
UNKNOWN_CLAUSE = {"type": "late_interaction", "field": "body", "query_tokens": [[0.1, 0.2]]}


@respx.mock
def test_documents_search_sends_an_unknown_clause_type() -> None:
    route = respx.post(SEARCH_URL).mock(
        return_value=httpx.Response(
            200, json={"matches": [], "namespace": "ns", "usage": {"read_units": 1}}
        )
    )

    Index(host=INDEX_HOST, api_key="k").documents.search(
        namespace="ns", top_k=3, score_by=[UNKNOWN_CLAUSE]
    )

    assert json.loads(route.calls.last.request.content)["score_by"] == [UNKNOWN_CLAUSE]


@respx.mock
async def test_async_documents_search_sends_an_unknown_clause_type() -> None:
    route = respx.post(SEARCH_URL).mock(
        return_value=httpx.Response(
            200, json={"matches": [], "namespace": "ns", "usage": {"read_units": 1}}
        )
    )

    async with AsyncIndex(host=INDEX_HOST, api_key="k") as index:
        await index.documents.search(namespace="ns", top_k=3, score_by=[UNKNOWN_CLAUSE])

    assert json.loads(route.calls.last.request.content)["score_by"] == [UNKNOWN_CLAUSE]


@respx.mock
def test_documents_search_rejects_a_non_string_clause_type() -> None:
    route = respx.post(SEARCH_URL)

    with pytest.raises(PineconeTypeError, match=r"^'score_by\[0\]': .*'type' must be a string"):
        Index(host=INDEX_HOST, api_key="k").documents.search(
            namespace="ns", top_k=3, score_by=[{"type": 5, "query": "x"}]
        )

    assert not route.called


@respx.mock
async def test_async_documents_search_rejects_a_non_string_clause_type() -> None:
    route = respx.post(SEARCH_URL)

    async with AsyncIndex(host=INDEX_HOST, api_key="k") as index:
        with pytest.raises(PineconeTypeError, match=r"^'score_by\[0\]': .*'type' must be a string"):
            await index.documents.search(
                namespace="ns", top_k=3, score_by=[{"type": 5, "query": "x"}]
            )

    assert not route.called
