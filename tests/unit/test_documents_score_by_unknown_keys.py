"""A dict ``score_by`` clause with a key its type does not define is sent, never dropped."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone._internal.documents_helpers import _build_search_documents_body
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import ApiError
from pinecone.index import Index
from pinecone.models.documents.requests import SearchDocumentsRequest

INDEX_HOST = "score-by-index-abc123.svc.us-east-1-aws.pinecone.io"
SEARCH_URL = f"https://{INDEX_HOST}/namespaces/ns1/documents/search"
SEARCH_OK = {"matches": [], "namespace": "ns1", "usage": {"read_units": 1}}
UNKNOWN_KEY_MESSAGE = (
    "'feilds' is not a key of a 'score_by' clause. Its keys are 'type', 'field' or 'fields', "
    "'query', 'values', 'sparse_values', 'parameters' and 'alias'."
)

CLAUSES: dict[str, dict[str, Any]] = {
    "text": {"query": "dark matter", "fields": ["abstract"]},
    "query_string": {"query": "title:entropy^5"},
    "dense_vector": {"field": "vec", "values": [0.1, 0.2]},
    "sparse_vector": {"field": "sp", "sparse_values": {"indices": [1], "values": [0.5]}},
    "embed": {"field": "body", "query": "fox"},
    "sparse_embed": {"field": "body", "query": "fox"},
}

kinds = pytest.mark.parametrize("kind", list(CLAUSES))


def _clause(kind: str, **extra: Any) -> dict[str, Any]:
    return {"type": kind, **CLAUSES[kind], **extra}


@pytest.fixture
def index() -> Iterator[Index]:
    client = Index(host=INDEX_HOST, api_key="test-key")
    yield client
    client.close()


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=INDEX_HOST, api_key="test-key")
    yield client
    await client.close()


class TestUnknownKeyOnDictClause:
    @kinds
    def test_request_model_keeps_the_key(self, kind: str) -> None:
        clause = _clause(kind, boost=2)
        assert SearchDocumentsRequest(score_by=[clause], top_k=3).score_by == [clause]

    @kinds
    def test_body_builder_sends_the_key(self, kind: str) -> None:
        body = _build_search_documents_body(
            score_by=[_clause(kind, boost=2)], top_k=3, include_fields=None, filter=None
        )
        assert body["score_by"] == [_clause(kind, boost=2)]

    def test_unknown_key_among_combined_text_clauses_is_sent(self) -> None:
        body = _build_search_documents_body(
            score_by=[_clause("text"), _clause("query_string", weight=3)],
            top_k=3,
            include_fields=None,
            filter=None,
        )
        assert body["score_by"][1] == _clause("query_string", weight=3)

    @kinds
    @respx.mock
    def test_sync_search_sends_the_key(self, index: Index, kind: str) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(namespace="ns1", top_k=3, score_by=[_clause(kind, boost=2)])
        assert json.loads(route.calls.last.request.content)["score_by"] == [_clause(kind, boost=2)]

    @kinds
    @respx.mock
    async def test_async_search_sends_the_key(self, async_index: AsyncIndex, kind: str) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(
            namespace="ns1", top_k=3, score_by=[_clause(kind, boost=2)]
        )
        assert json.loads(route.calls.last.request.content)["score_by"] == [_clause(kind, boost=2)]

    @respx.mock
    def test_server_400_for_a_misspelled_key_surfaces_intact(self, index: Index) -> None:
        respx.post(SEARCH_URL).mock(
            return_value=httpx.Response(400, json={"code": 3, "message": UNKNOWN_KEY_MESSAGE})
        )
        with pytest.raises(ApiError) as excinfo:
            index.documents.search(
                namespace="ns1",
                top_k=3,
                score_by=[{"type": "text", "feilds": ["abstract"], "query": "dark matter"}],
            )
        assert excinfo.value.status_code == 400
        assert UNKNOWN_KEY_MESSAGE in str(excinfo.value)

    @respx.mock
    async def test_async_server_400_for_a_misspelled_key_surfaces_intact(
        self, async_index: AsyncIndex
    ) -> None:
        respx.post(SEARCH_URL).mock(
            return_value=httpx.Response(400, json={"code": 3, "message": UNKNOWN_KEY_MESSAGE})
        )
        with pytest.raises(ApiError) as excinfo:
            await async_index.documents.search(
                namespace="ns1",
                top_k=3,
                score_by=[{"type": "text", "feilds": ["abstract"], "query": "dark matter"}],
            )
        assert excinfo.value.status_code == 400
        assert UNKNOWN_KEY_MESSAGE in str(excinfo.value)

    @respx.mock
    def test_valid_clause_is_sent_unchanged(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(namespace="ns1", top_k=3, score_by=[_clause("text")])
        assert json.loads(route.calls.last.request.content)["score_by"] == [_clause("text")]
