"""A dict ``score_by`` clause or ``fusion`` becomes its class only when nothing sent changes.

``SearchDocumentsRequest`` turns a dict that holds exactly what its clause class sends
into that class, so ``score_by[0].query`` reads it and the request equals its typed twin.
Every other dict stays a dict, building the request never raises because of the
conversion, and ``documents.search`` sends each dict byte for byte as written.
"""

from __future__ import annotations

import importlib
import json
import warnings
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal
from typing import Any, get_args

import httpx
import msgspec
import numpy as np
import pytest
import respx

from pinecone import (
    DenseVectorQuery,
    EmbedQuery,
    FusionClause,
    QueryStringQuery,
    RrfFusion,
    SparseEmbedQuery,
    SparseValues,
    SparseVectorQuery,
    TextQuery,
)
from pinecone._internal.documents_helpers import _build_search_documents_body
from pinecone.async_client.async_index import AsyncIndex
from pinecone.index import Index
from pinecone.models.documents.requests import ClauseDict, SearchDocumentsRequest
from pinecone.models.documents.score_by import DocumentScoringMethod

INDEX_HOST = "typed-view-abc123.svc.us-east-1-aws.pinecone.io"
SEARCH_URL = f"https://{INDEX_HOST}/namespaces/ns1/documents/search"
SEARCH_OK = {"matches": [], "namespace": "ns1", "usage": {"read_units": 1}}

TWINS: list[tuple[dict[str, Any], Any]] = [
    (
        {"type": "text", "query": "dark matter", "fields": ["abstract"]},
        TextQuery(query="dark matter", fields=["abstract"]),
    ),
    (
        {"type": "query_string", "query": "title:entropy^5", "alias": "lexical"},
        QueryStringQuery(query="title:entropy^5", alias="lexical"),
    ),
    (
        {"type": "dense_vector", "field": "vec", "values": [0.1, 0.2]},
        DenseVectorQuery(field="vec", values=[0.1, 0.2]),
    ),
    (
        {
            "type": "sparse_vector",
            "field": "sp",
            "sparse_values": {"indices": [1], "values": [0.5]},
        },
        SparseVectorQuery(field="sp", sparse_values=SparseValues(indices=[1], values=[0.5])),
    ),
    (
        {"type": "embed", "field": "body", "query": "fox", "parameters": {"task_type": "x"}},
        EmbedQuery(field="body", query="fox", parameters={"task_type": "x"}),
    ),
    (
        {"type": "sparse_embed", "field": "body", "query": "fox"},
        SparseEmbedQuery(field="body", query="fox"),
    ),
]

KEPT_AS_DICTS: dict[str, dict[str, Any]] = {
    "unknown key": {"type": "text", "query": "q", "fields": ["t"], "boost": 2},
    "unknown clause type": {"type": "hybrid", "query": "q", "fields": ["t"]},
    "no type": {"query": "q", "fields": ["t"]},
    "text with field": {"type": "text", "query": "q", "field": "t"},
    "dense with fields": {"type": "dense_vector", "fields": ["vec"], "values": [0.1]},
    "default written out": {"type": "text", "query": "q", "fields": ["t"], "alias": None},
    "integer values": {"type": "dense_vector", "field": "vec", "values": [1, 2]},
    "decimal values": {"type": "dense_vector", "field": "vec", "values": [Decimal("0.5")]},
    "numpy values": {"type": "dense_vector", "field": "vec", "values": np.array([0.5, 0.25])},
    "numpy sparse": {
        "type": "sparse_vector",
        "field": "sp",
        "sparse_values": {"indices": np.array([1]), "values": np.array([0.5])},
    },
    "wrong value type": {"type": "text", "query": True, "fields": ["t"]},
    "bare str fields": {"type": "text", "query": "q", "fields": "t"},
    "empty embed query": {"type": "embed", "field": "body", "query": ""},
    "missing required key": {"type": "dense_vector", "field": "vec"},
    "unencodable value": {
        "type": "embed",
        "field": "b",
        "query": "q",
        "parameters": {"k": object()},
    },
}

kept = pytest.mark.parametrize("clause", list(KEPT_AS_DICTS.values()), ids=list(KEPT_AS_DICTS))
twins = pytest.mark.parametrize(
    ("clause", "typed"), TWINS, ids=[clause["type"] for clause, _ in TWINS]
)

WIRE_CORPUS: dict[str, list[dict[str, Any]]] = {
    **{clause["type"]: [clause] for clause, _ in TWINS},
    **{
        name: [clause]
        for name, clause in KEPT_AS_DICTS.items()
        if name not in {"decimal values", "unencodable value"}
    },
    "keys out of class order": [{"fields": ["t"], "query": "q", "type": "text"}],
    "vector beside text, no fusion": [
        {"type": "dense_vector", "field": "vec", "values": [0.1]},
        {"type": "text", "query": "q", "fields": ["t"]},
    ],
}


def _ordered(content: bytes) -> Any:
    """Parse JSON keeping key order and the int/float distinction, for byte-level comparison."""
    return json.loads(content, object_pairs_hook=list)


def _as_sent(clause: dict[str, Any]) -> Any:
    return _ordered(json.dumps(clause, default=lambda value: value.tolist()).encode())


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


class TestDictThatMatchesItsClassBecomesIt:
    @twins
    def test_attributes_read_and_request_equals_its_typed_twin(
        self, clause: dict[str, Any], typed: Any
    ) -> None:
        request = SearchDocumentsRequest(score_by=[clause], top_k=3)
        assert type(request.score_by[0]) is type(typed)
        assert request.score_by[0] == typed
        assert request == SearchDocumentsRequest(score_by=[typed], top_k=3)

    def test_query_reads_as_in_11_0(self) -> None:
        request = SearchDocumentsRequest(
            score_by=[{"type": "text", "query": "q", "fields": ["t"]}], top_k=1
        )
        assert request.score_by[0].query == "q"  # type: ignore[union-attr]

    def test_key_order_does_not_matter(self) -> None:
        request = SearchDocumentsRequest(
            score_by=[{"fields": ["t"], "query": "q", "type": "text"}], top_k=1
        )
        assert request.score_by[0] == TextQuery(query="q", fields=["t"])

    def test_lone_vector_clause_converts_under_fusion(self) -> None:
        request = SearchDocumentsRequest(
            score_by=[{"type": "dense_vector", "field": "vec", "values": [0.1], "alias": "a"}],
            top_k=1,
            fusion={"type": "rrf"},
        )
        assert request.score_by == [DenseVectorQuery(field="vec", values=[0.1], alias="a")]

    def test_caller_list_is_not_mutated(self) -> None:
        clauses: list[Any] = [{"type": "text", "query": "q", "fields": ["t"]}]
        SearchDocumentsRequest(score_by=clauses, top_k=1)
        assert clauses == [{"type": "text", "query": "q", "fields": ["t"]}]
        assert isinstance(clauses[0], dict)


UNTYPED = {"unknown clause type", "no type"}


class TestDictThatDoesNotMatchStaysADict:
    @kept
    def test_kept_as_an_equal_dict_without_raising(self, clause: dict[str, Any]) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            request = SearchDocumentsRequest(score_by=[clause], top_k=3)
        entry = request.score_by[0]
        assert isinstance(entry, dict)
        assert dict(entry) == clause
        assert list(entry) == list(clause)

    @pytest.mark.parametrize(
        "clause",
        [clause for name, clause in KEPT_AS_DICTS.items() if name not in UNTYPED],
        ids=[name for name in KEPT_AS_DICTS if name not in UNTYPED],
    )
    def test_known_type_becomes_a_clause_dict(self, clause: dict[str, Any]) -> None:
        entry = SearchDocumentsRequest(score_by=[clause], top_k=3).score_by[0]
        assert type(entry) is ClauseDict

    @pytest.mark.parametrize(
        "clause",
        [KEPT_AS_DICTS[name] for name in sorted(UNTYPED)],
        ids=sorted(UNTYPED),
    )
    def test_unknown_type_stays_a_plain_dict(self, clause: dict[str, Any]) -> None:
        request = SearchDocumentsRequest(score_by=[clause], top_k=3)
        assert request.score_by[0] is clause

    def test_unknown_key_reads_by_key_and_fields_read_as_attributes(self) -> None:
        clause = {"type": "text", "query": "q", "fields": ["t"], "boost": 2}
        entry: Any = SearchDocumentsRequest(score_by=[clause], top_k=1).score_by[0]
        assert entry["boost"] == 2
        assert entry.query == "q"
        assert entry.fields == ["t"]
        assert entry == clause
        assert clause == entry

    def test_missing_field_raises_attribute_error_naming_the_key(self) -> None:
        clause = {"type": "text", "query": "q", "fields": ["t"], "boost": 2}
        entry: Any = SearchDocumentsRequest(score_by=[clause], top_k=1).score_by[0]
        with pytest.raises(AttributeError, match="'alias'"):
            entry.alias
        with pytest.raises(AttributeError):
            entry.boost

    def test_attributes_are_read_only(self) -> None:
        clause = {"type": "text", "query": "q", "fields": ["t"], "boost": 2}
        entry: Any = SearchDocumentsRequest(score_by=[clause], top_k=1).score_by[0]
        with pytest.raises(AttributeError):
            entry.query = "other"
        assert entry["query"] == "q"

    def test_dense_clause_dict_keeps_dict_methods(self) -> None:
        clause = {"type": "dense_vector", "field": "vec", "values": [1, 2]}
        entry: Any = SearchDocumentsRequest(score_by=[clause], top_k=1).score_by[0]
        assert type(entry) is ClauseDict
        assert list(entry.values()) == ["dense_vector", "vec", [1, 2]]
        assert list(entry.keys()) == ["type", "field", "values"]
        assert list(entry.items()) == list(clause.items())
        assert entry["values"] == [1, 2]
        assert entry.field == "vec"

    @pytest.mark.parametrize(
        "cls", [*get_args(DocumentScoringMethod), RrfFusion], ids=lambda cls: cls.__name__
    )
    def test_no_modeled_field_resolves_over_a_dict_attribute(self, cls: Any) -> None:
        entry = ClauseDict(
            {"type": cls.__struct_config__.tag}
            | dict.fromkeys(cls.__struct_encode_fields__, "modeled")
        )
        for name in cls.__struct_fields__:
            if hasattr(dict, name):
                assert getattr(entry, name) == object.__getattribute__(entry, name)

    def test_legacy_field_spelling_reads_as_attribute(self) -> None:
        clause = {"type": "text", "query": "q", "field": "t"}
        entry: Any = SearchDocumentsRequest(score_by=[clause], top_k=1).score_by[0]
        assert entry.field == "t"
        assert entry.query == "q"

    def test_clause_dict_encodes_as_written(self) -> None:
        clause = {"fields": ["t"], "query": "q", "type": "text", "boost": 2}
        request = SearchDocumentsRequest(score_by=[clause], top_k=1)
        assert msgspec.json.encode(request.score_by[0]) == msgspec.json.encode(clause)

    @pytest.mark.parametrize(
        "vector",
        [clause for clause, _ in TWINS[2:]],
        ids=[clause["type"] for clause, _ in TWINS[2:]],
    )
    def test_vector_dict_beside_others_without_fusion_stays_a_dict(
        self, vector: dict[str, Any]
    ) -> None:
        request = SearchDocumentsRequest(
            score_by=[vector, {"type": "text", "query": "q", "fields": ["t"]}], top_k=1
        )
        entry: Any = request.score_by[0]
        assert type(entry) is ClauseDict
        assert entry == vector
        assert entry.field == vector["field"]
        rebuilt = msgspec.structs.replace(request, top_k=2).score_by[0]
        assert type(rebuilt) is ClauseDict
        assert rebuilt == vector

    @pytest.mark.parametrize(
        "vector",
        [clause for clause, _ in TWINS[2:]],
        ids=[clause["type"] for clause, _ in TWINS[2:]],
    )
    def test_removing_fusion_from_a_dict_request_is_not_refused(
        self, vector: dict[str, Any]
    ) -> None:
        text = {"type": "text", "query": "q", "fields": ["t"]}
        request = SearchDocumentsRequest(score_by=[vector, text], top_k=1, fusion={"type": "rrf"})
        assert type(request.score_by[0]) is ClauseDict
        assert request.score_by[1] == TextQuery(query="q", fields=["t"])
        unfused = msgspec.structs.replace(request, fusion=None)
        assert type(unfused.score_by[0]) is ClauseDict
        assert unfused.score_by[0] == vector

    def test_removing_fusion_from_a_typed_request_is_still_refused(self) -> None:
        request = SearchDocumentsRequest(
            score_by=[
                DenseVectorQuery(field="vec", values=[0.1]),
                TextQuery(query="q", fields=["t"]),
            ],
            top_k=1,
            fusion=RrfFusion(),
        )
        with pytest.raises(ValueError, match="must appear alone"):
            msgspec.structs.replace(request, fusion=None)

    def test_typed_vector_clause_beside_others_is_still_refused(self) -> None:
        with pytest.raises(ValueError, match="must appear alone"):
            SearchDocumentsRequest(
                score_by=[
                    DenseVectorQuery(field="vec", values=[0.1]),
                    {"type": "text", "query": "q", "fields": ["t"]},
                ],
                top_k=1,
            )


class TestDictFusion:
    def test_matching_dict_becomes_rrf_fusion(self) -> None:
        fusion = {"type": "rrf", "window": 50, "clauses": {"a": {"weight": 2.0}}}
        request = SearchDocumentsRequest(
            score_by=[{"type": "text", "query": "q", "fields": ["t"], "alias": "a"}],
            top_k=1,
            fusion=fusion,
        )
        twin = RrfFusion(window=50, clauses={"a": FusionClause(weight=2.0)})
        assert request.fusion == twin
        assert request.fusion.window == 50

    @pytest.mark.parametrize(
        "fusion",
        [
            {"type": "rrf", "clauses": {"a": {"weight": 2}}},
            {"type": "rrf", "window": 50, "normalize": True},
            {"type": "rrf", "window": True},
            {"type": "rrf", "window": None},
        ],
        ids=["integer weight", "unknown key", "wrong type", "default written"],
    )
    def test_other_rrf_dicts_stay_clause_dicts(self, fusion: dict[str, Any]) -> None:
        request = SearchDocumentsRequest(
            score_by=[{"type": "text", "query": "q", "fields": ["t"]}], top_k=1, fusion=fusion
        )
        assert type(request.fusion) is ClauseDict
        assert request.fusion == fusion

    def test_rrf_clause_dict_reads_fields_as_attributes(self) -> None:
        fusion = {"type": "rrf", "window": 50, "normalize": True}
        request = SearchDocumentsRequest(
            score_by=[{"type": "text", "query": "q", "fields": ["t"]}], top_k=1, fusion=fusion
        )
        entry: Any = request.fusion
        assert entry.window == 50
        assert entry["normalize"] is True

    def test_unknown_fusion_type_stays_a_plain_dict(self) -> None:
        fusion = {"type": "weighted"}
        request = SearchDocumentsRequest(
            score_by=[{"type": "text", "query": "q", "fields": ["t"]}], top_k=1, fusion=fusion
        )
        assert request.fusion is fusion


class TestWireIsTheDictAsWritten:
    @pytest.mark.parametrize("clauses", list(WIRE_CORPUS.values()), ids=list(WIRE_CORPUS))
    def test_body_builder(self, clauses: list[dict[str, Any]]) -> None:
        body = _build_search_documents_body(
            score_by=clauses, top_k=3, include_fields=None, filter=None
        )
        sent = _ordered(json.dumps(body["score_by"]).encode())
        assert sent == [_as_sent(clause) for clause in clauses]

    @pytest.mark.parametrize("clauses", list(WIRE_CORPUS.values()), ids=list(WIRE_CORPUS))
    @respx.mock
    def test_sync_search(self, index: Index, clauses: list[dict[str, Any]]) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(namespace="ns1", top_k=3, score_by=clauses)
        sent = _ordered(route.calls.last.request.content)
        assert dict(sent)["score_by"] == [_as_sent(clause) for clause in clauses]

    @pytest.mark.parametrize("clauses", list(WIRE_CORPUS.values()), ids=list(WIRE_CORPUS))
    @respx.mock
    async def test_async_search(
        self, async_index: AsyncIndex, clauses: list[dict[str, Any]]
    ) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(namespace="ns1", top_k=3, score_by=clauses)
        sent = _ordered(route.calls.last.request.content)
        assert dict(sent)["score_by"] == [_as_sent(clause) for clause in clauses]

    @respx.mock
    def test_sync_fusion_dict_keeps_its_key_order(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        fusion = {"window": 50, "type": "rrf"}
        index.documents.search(
            namespace="ns1",
            top_k=3,
            score_by=[{"type": "text", "query": "q", "fields": ["t"]}],
            fusion=fusion,
        )
        assert dict(_ordered(route.calls.last.request.content))["fusion"] == _as_sent(fusion)

    @respx.mock
    async def test_async_fusion_dict_keeps_its_key_order(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        fusion = {"window": 50, "type": "rrf"}
        await async_index.documents.search(
            namespace="ns1",
            top_k=3,
            score_by=[{"type": "text", "query": "q", "fields": ["t"]}],
            fusion=fusion,
        )
        assert dict(_ordered(route.calls.last.request.content))["fusion"] == _as_sent(fusion)


HELD_CLAUSES: list[Any] = [
    {"fields": ["t"], "type": "text", "query": "q", "boost": 2},
    {"type": "dense_vector", "values": [1, 2], "field": "vec"},
]
HELD_FUSION: dict[str, Any] = {"window": 50, "type": "rrf", "normalize": True}


class TestClauseDictIsSentAsWritten:
    def _held(self) -> SearchDocumentsRequest:
        request = SearchDocumentsRequest(score_by=HELD_CLAUSES, top_k=1, fusion=HELD_FUSION)
        assert all(type(entry) is ClauseDict for entry in request.score_by)
        assert type(request.fusion) is ClauseDict
        return request

    def _check(self, content: bytes) -> None:
        sent = dict(_ordered(content))
        assert sent["score_by"] == [_as_sent(clause) for clause in HELD_CLAUSES]
        assert sent["fusion"] == _as_sent(HELD_FUSION)

    @respx.mock
    def test_sync_search(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        held = self._held()
        index.documents.search(namespace="ns1", top_k=1, score_by=held.score_by, fusion=held.fusion)
        self._check(route.calls.last.request.content)

    @respx.mock
    async def test_async_search(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        held = self._held()
        await async_index.documents.search(
            namespace="ns1", top_k=1, score_by=held.score_by, fusion=held.fusion
        )
        self._check(route.calls.last.request.content)


FUSED_DICTS: list[Any] = [
    {"type": "dense_vector", "field": "vec", "values": [0.1]},
    {"type": "text", "query": "q", "fields": ["t"]},
]


class TestFusionRemovedFromADictRequestIsSent:
    def _unfused(self) -> SearchDocumentsRequest:
        fused = SearchDocumentsRequest(score_by=FUSED_DICTS, top_k=1, fusion={"type": "rrf"})
        return msgspec.structs.replace(fused, fusion=None)

    @respx.mock
    def test_sync_search(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(namespace="ns1", top_k=1, score_by=self._unfused().score_by)
        sent = dict(_ordered(route.calls.last.request.content))
        assert sent["score_by"] == [_as_sent(FUSED_DICTS[0]), _as_sent(FUSED_DICTS[1])]
        assert "fusion" not in sent

    @respx.mock
    async def test_async_search(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(
            namespace="ns1", top_k=1, score_by=self._unfused().score_by
        )
        sent = dict(_ordered(route.calls.last.request.content))
        assert sent["score_by"] == [_as_sent(FUSED_DICTS[0]), _as_sent(FUSED_DICTS[1])]
        assert "fusion" not in sent


@pytest.mark.parametrize(
    "module_path", ["pinecone", "pinecone.models", "pinecone.models.documents"]
)
def test_clause_dict_is_exported_where_the_other_documents_models_are(module_path: str) -> None:
    module = importlib.import_module(module_path)
    assert module.ClauseDict is ClauseDict
    assert "ClauseDict" in module.__all__
    assert module.SearchDocumentsRequest is SearchDocumentsRequest
