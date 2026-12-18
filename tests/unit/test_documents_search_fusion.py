"""Rank fusion on ``index.documents.search``: ``fusion=``, ``RrfFusion``, ``FusionClause`` and ``alias``."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import msgspec
import numpy as np
import pytest
import respx

import pinecone
import pinecone.models
import pinecone.models.documents
from pinecone import FusionClause, RrfFusion
from pinecone._internal.documents_helpers import _build_search_documents_body
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import ApiError, FailedPreconditionError, PineconeTypeError
from pinecone.index import Index
from pinecone.models.documents.score_by import (
    DenseVectorQuery,
    EmbedQuery,
    QueryStringQuery,
    SparseEmbedQuery,
    SparseVectorQuery,
    TextQuery,
)
from pinecone.models.vectors.sparse import SparseValues

INDEX_HOST = "fusion-index-abc123.svc.us-east-1-aws.pinecone.io"
NS = "articles-en"
SEARCH_URL = f"https://{INDEX_HOST}/namespaces/{NS}/documents/search"
SEARCH_OK = {"matches": [], "namespace": NS, "usage": {"read_units": 1}}


def _error(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"code": code, "message": message}, "status": status}
    )


FUSION_NOT_ENABLED = (
    "Rank fusion ('fusion' in a document search) is not enabled for this index yet. Remove "
    "'fusion' and search with a single 'score_by' clause, or with only 'text' and "
    "'query_string' clauses."
)
UNKNOWN_ALIAS = (
    "'fusion.clauses' names 'lexicl', which is not the alias of any 'score_by' clause. Set "
    "\"alias\": \"lexicl\" on that clause, or remove 'lexicl' from 'fusion.clauses'."
)

TYPED: dict[str, Any] = {
    "score_by": [
        TextQuery(query="roman aqueduct", fields=["body"], alias="lexical"),
        EmbedQuery(field="body", query="how did Rome move water", alias="semantic"),
    ],
    "fusion": RrfFusion(
        rank_constant=60,
        clauses={
            "lexical": FusionClause(weight=2, window=50),
            "semantic": FusionClause(weight=1, window=300),
        },
    ),
}
WIRE: dict[str, Any] = {
    "score_by": [
        {"type": "text", "fields": ["body"], "query": "roman aqueduct", "alias": "lexical"},
        {"type": "embed", "field": "body", "query": "how did Rome move water", "alias": "semantic"},
    ],
    "fusion": {
        "type": "rrf",
        "rank_constant": 60,
        "clauses": {
            "lexical": {"weight": 2, "window": 50},
            "semantic": {"weight": 1, "window": 300},
        },
    },
    "top_k": 10,
}


def type_name(value: Any) -> str:
    return type(value).__name__


def _build(score_by: Any, fusion: Any = None, top_k: int = 10) -> dict[str, Any]:
    return _build_search_documents_body(
        score_by=score_by, top_k=top_k, include_fields=None, filter=None, fusion=fusion
    )


def _body(route: respx.Route) -> dict[str, Any]:
    return dict(json.loads(route.calls.last.request.content))


def _fused() -> RrfFusion:
    return RrfFusion(clauses={"lexical": FusionClause(weight=2, window=50)})


def _changed(attribute: str, value: Any) -> RrfFusion:
    fusion = _fused()
    setattr(fusion, attribute, value)
    return fusion


def _changed_clause(attribute: str, value: Any) -> RrfFusion:
    fusion = _fused()
    assert fusion.clauses is not None
    setattr(fusion.clauses["lexical"], attribute, value)
    return fusion


def _replaced_clause(value: Any) -> RrfFusion:
    fusion = _fused()
    assert fusion.clauses is not None
    fusion.clauses["lexical"] = value
    return fusion


CHANGED_AFTER_CONSTRUCTION = [
    pytest.param(lambda: _changed("window", 1.5), id="window-float"),
    pytest.param(lambda: _changed("window", True), id="window-bool"),
    pytest.param(lambda: _changed("rank_constant", "60"), id="rank_constant-str"),
    pytest.param(lambda: _changed("clauses", [FusionClause(weight=1)]), id="clauses-list"),
    pytest.param(lambda: _changed_clause("weight", True), id="clause-weight-bool"),
    pytest.param(lambda: _changed_clause("window", 2.5), id="clause-window-float"),
    pytest.param(lambda: _replaced_clause({"weight": 2}), id="clause-replaced-by-dict"),
    pytest.param(lambda: _replaced_clause(1.5), id="clause-replaced-by-float"),
]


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


class TestExports:
    @pytest.mark.parametrize("module", [pinecone, pinecone.models, pinecone.models.documents])
    def test_importable_from_every_public_module(self, module: Any) -> None:
        assert module.RrfFusion is RrfFusion
        assert module.FusionClause is FusionClause
        assert {"RrfFusion", "FusionClause"} <= set(module.__all__)


class TestAlias:
    @pytest.mark.parametrize(
        "clause",
        [
            TextQuery(query="fox", fields=["body"], alias="a"),
            QueryStringQuery(query="body:fox", alias="a"),
            DenseVectorQuery(field="v", values=[0.1], alias="a"),
            SparseVectorQuery(
                field="s", sparse_values=SparseValues(indices=[1], values=[0.5]), alias="a"
            ),
            EmbedQuery(field="body", query="fox", alias="a"),
            SparseEmbedQuery(field="body", query="fox", alias="a"),
        ],
        ids=lambda c: type(c).__name__,
    )
    def test_set_alias_is_on_the_wire(self, clause: Any) -> None:
        assert msgspec.to_builtins(clause)["alias"] == "a"

    @pytest.mark.parametrize(
        "clause",
        [
            TextQuery(query="fox", fields=["body"]),
            QueryStringQuery(query="body:fox"),
            DenseVectorQuery(field="v", values=[0.1]),
            SparseVectorQuery(field="s", sparse_values=SparseValues(indices=[1], values=[0.5])),
            EmbedQuery(field="body", query="fox"),
            SparseEmbedQuery(field="body", query="fox"),
        ],
        ids=lambda c: type(c).__name__,
    )
    def test_unset_alias_stays_off_the_wire(self, clause: Any) -> None:
        assert "alias" not in msgspec.to_builtins(clause)

    def test_non_str_alias_rejected(self) -> None:
        with pytest.raises(PineconeTypeError, match="'alias' must be a str"):
            TextQuery(query="fox", fields=["body"], alias=1)  # type: ignore[arg-type]


class TestTypedFusion:
    def test_empty_rrf_fusion_is_just_the_tag(self) -> None:
        assert msgspec.to_builtins(RrfFusion()) == {"type": "rrf"}

    def test_unset_fields_never_appear(self) -> None:
        fusion = RrfFusion(window=200, clauses={"a": FusionClause(weight=1.5)})
        assert msgspec.to_builtins(fusion) == {
            "type": "rrf",
            "window": 200,
            "clauses": {"a": {"weight": 1.5}},
        }

    @pytest.mark.parametrize(
        "build",
        [
            lambda: RrfFusion(window=True),
            lambda: RrfFusion(window=2.5),  # type: ignore[arg-type]
            lambda: RrfFusion(rank_constant="60"),  # type: ignore[arg-type]
            lambda: RrfFusion(rank_constant=False),
            lambda: FusionClause(window=2.5),  # type: ignore[arg-type]
            lambda: FusionClause(window=True),
            lambda: FusionClause(weight=True),
            lambda: FusionClause(weight="2"),  # type: ignore[arg-type]
        ],
        ids=[
            "window-bool",
            "window-float",
            "rank_constant-str",
            "rank_constant-bool",
            "clause-window-float",
            "clause-window-bool",
            "clause-weight-bool",
            "clause-weight-str",
        ],
    )
    def test_wrong_types_rejected(self, build: Any) -> None:
        with pytest.raises(PineconeTypeError, match=r"must be an? (integer|number), not"):
            build()

    @pytest.mark.parametrize(
        "build,booleans_named",
        [
            (lambda: RrfFusion(window=True), True),
            (lambda: RrfFusion(window=np.True_), True),  # type: ignore[arg-type]
            (lambda: FusionClause(weight=False), True),
            (lambda: RrfFusion(window=2.5), False),  # type: ignore[arg-type]
            (lambda: FusionClause(weight="2"), False),  # type: ignore[arg-type]
        ],
        ids=["bool", "numpy-bool", "weight-bool", "float", "str"],
    )
    def test_booleans_are_named_only_for_a_bool(self, build: Any, booleans_named: bool) -> None:
        with pytest.raises(PineconeTypeError) as excinfo:
            build()
        assert ("booleans are not accepted" in str(excinfo.value)) is booleans_named

    @pytest.mark.parametrize(
        "value", [np.int64(200), np.int32(200), np.uint16(200), 200], ids=type_name
    )
    def test_integer_fields_take_any_integer_as_an_int(self, value: Any) -> None:
        fusion = RrfFusion(
            window=value, rank_constant=value, clauses={"a": FusionClause(window=value)}
        )
        assert fusion.window == 200 and type(fusion.window) is int
        assert fusion.rank_constant == 200 and type(fusion.rank_constant) is int
        assert fusion.clauses is not None
        assert type(fusion.clauses["a"].window) is int
        assert json.loads(msgspec.json.encode(fusion)) == {
            "type": "rrf",
            "window": 200,
            "rank_constant": 200,
            "clauses": {"a": {"window": 200}},
        }

    @pytest.mark.parametrize(
        "clauses",
        [[FusionClause(weight=1)], {"a": {"weight": 1}}, {1: FusionClause(weight=1)}],
        ids=["list", "dict-value", "int-key"],
    )
    def test_clauses_must_map_aliases_to_fusion_clauses(self, clauses: Any) -> None:
        with pytest.raises(PineconeTypeError, match="RrfFusion 'clauses"):
            RrfFusion(clauses=clauses)

    def test_unknown_keyword_rejected(self) -> None:
        with pytest.raises(TypeError, match="k"):
            RrfFusion(k=60)  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        "weight,expected",
        [(2, 2), (1.5, 1.5), (np.float32(2.0), 2.0), (np.float64(0.5), 0.5), (np.int64(3), 3)],
        ids=["int", "float", "float32", "float64", "int64"],
    )
    def test_weight_encodes_as_a_json_number(self, weight: Any, expected: float) -> None:
        clause = FusionClause(weight=weight)
        encoded = json.loads(msgspec.json.encode(clause))
        assert encoded == {"weight": expected}

    def test_values_the_server_rejects_are_sent(self) -> None:
        """Weight sign, window range, clause count and alias matching are the server's."""
        fusion = RrfFusion(
            rank_constant=0,
            clauses={f"c{i}": FusionClause(weight=-1, window=0) for i in range(4)},
        )
        body = _build([TextQuery(query="fox", fields=["body"])], fusion)
        assert body["fusion"]["rank_constant"] == 0
        assert body["fusion"]["clauses"]["c3"] == {"weight": -1, "window": 0}


class TestBody:
    def test_typed_and_dict_input_build_the_same_body(self) -> None:
        typed = _build(TYPED["score_by"], TYPED["fusion"])
        plain = _build(WIRE["score_by"], WIRE["fusion"])
        assert typed == plain == WIRE

    def test_no_fusion_means_no_fusion_key(self) -> None:
        body = _build([TextQuery(query="fox", fields=["body"])])
        assert body == {
            "score_by": [{"type": "text", "fields": ["body"], "query": "fox"}],
            "top_k": 10,
        }

    def test_fusion_dict_is_sent_as_given(self) -> None:
        fusion = {"type": "rrf", "invented": {"nested": [1, 2]}, "clauses": {"a": {"weigth": 2}}}
        assert _build(WIRE["score_by"], fusion)["fusion"] == fusion

    def test_fusion_dict_is_copied_not_mutated(self) -> None:
        fusion = {"type": "rrf"}
        body = _build(WIRE["score_by"], fusion)
        assert body["fusion"] == fusion
        body["fusion"]["window"] = 5
        assert fusion == {"type": "rrf"}

    def test_dict_clause_with_alias_and_invented_key_is_sent_as_given(self) -> None:
        clause = {"type": "embed", "field": "body", "query": "fox", "alias": "s", "invented": 1}
        assert _build([clause], {"type": "rrf"})["score_by"] == [clause]

    def test_numpy_arrays_in_a_dict_clause_are_sent_as_lists(self) -> None:
        dense = {"type": "dense_vector", "field": "v", "values": np.array([0.25, 0.5])}
        sparse = {
            "type": "sparse_vector",
            "field": "s",
            "sparse_values": {"indices": np.array([3, 7]), "values": np.array([0.5, 0.25])},
        }
        body = _build([dense, sparse], {"type": "rrf"})
        assert json.loads(json.dumps(body))["score_by"] == [
            {"type": "dense_vector", "field": "v", "values": [0.25, 0.5]},
            {
                "type": "sparse_vector",
                "field": "s",
                "sparse_values": {"indices": [3, 7], "values": [0.5, 0.25]},
            },
        ]

    def test_unencodable_value_in_a_dict_clause_is_a_type_error(self) -> None:
        with pytest.raises(PineconeTypeError, match="cannot be JSON-encoded"):
            _build([{"type": "text", "fields": ["body"], "query": object()}])

    @pytest.mark.parametrize("build", CHANGED_AFTER_CONSTRUCTION)
    def test_value_changed_after_construction_rejected(self, build: Any) -> None:
        with pytest.raises(PineconeTypeError, match=r"RrfFusion|FusionClause"):
            _build(WIRE["score_by"], build())

    def test_integer_assigned_after_construction_is_sent_as_an_int(self) -> None:
        fusion = _changed("rank_constant", np.int64(30))
        assert _build(WIRE["score_by"], fusion)["fusion"]["rank_constant"] == 30
        assert type(fusion.rank_constant) is int

    @pytest.mark.parametrize("fusion", [["rrf"], "rrf", 60], ids=["list", "str", "int"])
    def test_fusion_of_the_wrong_type_rejected(self, fusion: Any) -> None:
        with pytest.raises(PineconeTypeError, match="'fusion' must be a dict or an RrfFusion"):
            _build(WIRE["score_by"], fusion)


class TestSyncSearch:
    @respx.mock
    def test_typed_fusion_reaches_the_wire(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(namespace=NS, top_k=10, **TYPED)
        assert _body(route) == WIRE

    @respx.mock
    def test_dict_fusion_reaches_the_wire(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(
            namespace=NS, top_k=10, score_by=WIRE["score_by"], fusion=WIRE["fusion"]
        )
        assert _body(route) == WIRE

    @respx.mock
    def test_fusion_not_enabled_is_failed_precondition(self, index: Index) -> None:
        respx.post(SEARCH_URL).mock(
            return_value=_error(412, "FAILED_PRECONDITION", FUSION_NOT_ENABLED)
        )
        with pytest.raises(FailedPreconditionError) as excinfo:
            index.documents.search(namespace=NS, top_k=10, **TYPED)
        assert excinfo.value.status_code == 412
        assert excinfo.value.error_code == "FAILED_PRECONDITION"
        assert FUSION_NOT_ENABLED in str(excinfo.value)

    @respx.mock
    def test_server_400_surfaces_intact(self, index: Index) -> None:
        respx.post(SEARCH_URL).mock(return_value=_error(400, "INVALID_ARGUMENT", UNKNOWN_ALIAS))
        with pytest.raises(ApiError) as excinfo:
            index.documents.search(
                namespace=NS,
                top_k=10,
                score_by=TYPED["score_by"],
                fusion=RrfFusion(clauses={"lexicl": FusionClause(weight=2)}),
            )
        assert excinfo.value.status_code == 400
        assert excinfo.value.error_code == "INVALID_ARGUMENT"
        assert UNKNOWN_ALIAS in str(excinfo.value)

    @respx.mock
    @pytest.mark.parametrize("build", CHANGED_AFTER_CONSTRUCTION)
    def test_fusion_changed_after_construction_sends_nothing(
        self, index: Index, build: Any
    ) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError):
            index.documents.search(
                namespace=NS, top_k=10, score_by=WIRE["score_by"], fusion=build()
            )
        assert not route.called

    @respx.mock
    def test_wrong_fusion_type_sends_nothing(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError, match="'fusion'"):
            index.documents.search(
                namespace=NS,
                top_k=10,
                score_by=WIRE["score_by"],
                fusion=["rrf"],  # type: ignore[arg-type]
            )
        assert not route.called


class TestAsyncSearch:
    @respx.mock
    async def test_typed_fusion_reaches_the_wire(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(namespace=NS, top_k=10, **TYPED)
        assert _body(route) == WIRE

    @respx.mock
    async def test_dict_fusion_reaches_the_wire(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(
            namespace=NS, top_k=10, score_by=WIRE["score_by"], fusion=WIRE["fusion"]
        )
        assert _body(route) == WIRE

    @respx.mock
    async def test_fusion_not_enabled_is_failed_precondition(self, async_index: AsyncIndex) -> None:
        respx.post(SEARCH_URL).mock(
            return_value=_error(412, "FAILED_PRECONDITION", FUSION_NOT_ENABLED)
        )
        with pytest.raises(FailedPreconditionError) as excinfo:
            await async_index.documents.search(namespace=NS, top_k=10, **TYPED)
        assert excinfo.value.status_code == 412
        assert excinfo.value.error_code == "FAILED_PRECONDITION"
        assert FUSION_NOT_ENABLED in str(excinfo.value)

    @respx.mock
    async def test_server_400_surfaces_intact(self, async_index: AsyncIndex) -> None:
        respx.post(SEARCH_URL).mock(return_value=_error(400, "INVALID_ARGUMENT", UNKNOWN_ALIAS))
        with pytest.raises(ApiError) as excinfo:
            await async_index.documents.search(
                namespace=NS,
                top_k=10,
                score_by=TYPED["score_by"],
                fusion=RrfFusion(clauses={"lexicl": FusionClause(weight=2)}),
            )
        assert excinfo.value.status_code == 400
        assert excinfo.value.error_code == "INVALID_ARGUMENT"
        assert UNKNOWN_ALIAS in str(excinfo.value)

    @respx.mock
    @pytest.mark.parametrize("build", CHANGED_AFTER_CONSTRUCTION)
    async def test_fusion_changed_after_construction_sends_nothing(
        self, async_index: AsyncIndex, build: Any
    ) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError):
            await async_index.documents.search(
                namespace=NS, top_k=10, score_by=WIRE["score_by"], fusion=build()
            )
        assert not route.called

    @respx.mock
    async def test_wrong_fusion_type_sends_nothing(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError, match="'fusion'"):
            await async_index.documents.search(
                namespace=NS,
                top_k=10,
                score_by=WIRE["score_by"],
                fusion=["rrf"],  # type: ignore[arg-type]
            )
        assert not route.called


@respx.mock
async def test_sync_and_async_send_identical_bodies(index: Index, async_index: AsyncIndex) -> None:
    route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
    index.documents.search(namespace=NS, top_k=10, **TYPED)
    await async_index.documents.search(namespace=NS, top_k=10, **TYPED)
    sync_request, async_request = (call.request for call in route.calls)
    assert sync_request.content == async_request.content
