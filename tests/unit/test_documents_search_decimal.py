"""Search sends a ``Decimal`` in ``score_by`` and ``fusion`` as an int or a float.

A whole-number ``Decimal`` that fits in a signed 64-bit integer is sent as an
int, and any other as a float.

Everywhere else, such as in ``filter``, a ``Decimal`` is still refused before
anything is sent.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal
from typing import Any

import httpx
import pytest
import respx

from pinecone import DenseVectorQuery
from pinecone._internal.documents_helpers import _build_search_documents_body
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError
from pinecone.index import Index

INDEX_HOST = "decimal-scope-abc123.svc.us-east-1-aws.pinecone.io"
NS = "articles-en"
SEARCH_URL = f"https://{INDEX_HOST}/namespaces/{NS}/documents/search"
SEARCH_OK = {"matches": [], "namespace": NS, "usage": {"read_units": 1}}

DENSE = {"type": "dense_vector", "field": "v", "values": [Decimal("0.25"), Decimal("-0.5")]}
DENSE_WIRE = {"type": "dense_vector", "field": "v", "values": [0.25, -0.5]}
SPARSE = {
    "type": "sparse_vector",
    "field": "s",
    "sparse_values": {"indices": [3, 7], "values": [Decimal("0.125"), Decimal("1.5")]},
}
SPARSE_WIRE = {
    "type": "sparse_vector",
    "field": "s",
    "sparse_values": {"indices": [3, 7], "values": [0.125, 1.5]},
}
FUSION = {"type": "rrf", "clauses": {"a": {"weight": Decimal("2.5")}, "b": {"weight": 1}}}
FUSION_WIRE = {"type": "rrf", "clauses": {"a": {"weight": 2.5}, "b": {"weight": 1}}}
DECIMAL_FILTER = {"price": {"$eq": Decimal("9.75")}}
INTEGRAL_SPARSE = {
    "type": "sparse_vector",
    "field": "s",
    "sparse_values": {"indices": [Decimal(3), Decimal("7.0")], "values": [Decimal("0.5"), 1.5]},
}
INTEGRAL_SPARSE_WIRE = {
    "type": "sparse_vector",
    "field": "s",
    "sparse_values": {"indices": [3, 7], "values": [0.5, 1.5]},
}
INTEGRAL_FUSION = {"type": "rrf", "window": Decimal(50), "clauses": {"a": {"window": Decimal(60)}}}
INTEGRAL_FUSION_WIRE = {"type": "rrf", "window": 50, "clauses": {"a": {"window": 60}}}


def _search(**kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"score_by": [DENSE], "top_k": 5, "include_fields": None}
    args.update(kwargs)
    args.setdefault("filter", None)
    return _build_search_documents_body(**args)


def _wire(body: dict[str, Any]) -> Any:
    return json.loads(json.dumps(body))


def _dense(value: Any) -> dict[str, Any]:
    return {"type": "dense_vector", "field": "v", "values": [value]}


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


class TestBody:
    def test_dense_clause_values_are_floats(self) -> None:
        body = _search()
        assert body["score_by"] == [DENSE_WIRE]
        assert all(type(v) is float for v in body["score_by"][0]["values"])

    def test_sparse_clause_values_are_floats(self) -> None:
        assert _search(score_by=[SPARSE])["score_by"] == [SPARSE_WIRE]

    def test_fusion_weight_is_a_float(self) -> None:
        body = _search(score_by=[{**DENSE, "alias": "a"}, {**SPARSE, "alias": "b"}], fusion=FUSION)
        assert _wire(body)["fusion"] == FUSION_WIRE
        assert type(body["fusion"]["clauses"]["a"]["weight"]) is float

    def test_whole_number_sparse_indices_are_ints(self) -> None:
        body = _search(score_by=[INTEGRAL_SPARSE])
        assert body["score_by"] == [INTEGRAL_SPARSE_WIRE]
        indices = body["score_by"][0]["sparse_values"]["indices"]
        assert [type(i) for i in indices] == [int, int]
        assert json.dumps(indices) == "[3, 7]"

    def test_whole_number_fusion_windows_are_ints(self) -> None:
        body = _search(score_by=[{**DENSE, "alias": "a"}], fusion=INTEGRAL_FUSION)
        assert body["fusion"] == INTEGRAL_FUSION_WIRE
        assert type(body["fusion"]["window"]) is int
        assert type(body["fusion"]["clauses"]["a"]["window"]) is int

    @pytest.mark.parametrize(
        ("decimal", "number"),
        [
            (Decimal(2**63 - 1), 2**63 - 1),
            (Decimal(-(2**63) + 1), -(2**63) + 1),
            (Decimal(2**63), float(2**63)),
            (Decimal("1.5"), 1.5),
            (Decimal("-0"), 0),
        ],
        ids=["int64-max", "int64-min", "beyond-int64", "fraction", "negative-zero"],
    )
    def test_whole_numbers_in_int64_range_are_ints(self, decimal: Decimal, number: Any) -> None:
        value = _search(score_by=[_dense(decimal)])["score_by"][0]["values"][0]
        assert value == number
        assert type(value) is type(number)

    def test_keys_and_other_values_are_kept_as_written(self) -> None:
        clause = {**DENSE, "alias": "a", "future_key": {"n": 3, "s": "x"}}
        assert _search(score_by=[clause])["score_by"] == [
            {**DENSE_WIRE, "alias": "a", "future_key": {"n": 3, "s": "x"}}
        ]

    def test_typed_clause_values_are_floats(self) -> None:
        clause = DenseVectorQuery(field="v", values=[Decimal("0.25")])  # type: ignore[list-item]
        assert _search(score_by=[clause])["score_by"][0]["values"] == [0.25]

    def test_caller_dicts_are_not_changed(self) -> None:
        clause = {"type": "dense_vector", "field": "v", "values": [Decimal("0.25")]}
        fusion: dict[str, Any] = {"type": "rrf", "clauses": {"a": {"weight": Decimal("2.5")}}}
        _search(score_by=[{**clause, "alias": "a"}], fusion=fusion)
        assert clause["values"] == [Decimal("0.25")]
        assert fusion["clauses"]["a"]["weight"] == Decimal("2.5")

    @pytest.mark.parametrize(
        ("decimal", "number"),
        [
            (Decimal("NaN"), float("nan")),
            (Decimal("sNaN"), float("nan")),
            (Decimal("Infinity"), float("inf")),
            (Decimal("-Infinity"), float("-inf")),
        ],
        ids=["nan", "snan", "inf", "-inf"],
    )
    def test_non_finite_decimal_raises_as_a_non_finite_float(
        self, index: Index, decimal: Decimal, number: float
    ) -> None:
        errors = []
        for value in (decimal, number):
            with respx.mock:
                route = respx.post(SEARCH_URL).mock(
                    return_value=httpx.Response(200, json=SEARCH_OK)
                )
                with pytest.raises(PineconeValueError) as excinfo:
                    index.documents.search(namespace=NS, top_k=5, score_by=[_dense(value)])
                assert not route.called
            errors.append(str(excinfo.value))
        assert errors[0] == errors[1]
        assert errors[0].startswith("at score_by[0].values[0]: ")

    @pytest.mark.parametrize("decimal", [Decimal("1e400"), Decimal("-1e400")])
    def test_decimal_beyond_float_range_raises_as_non_finite(
        self, index: Index, decimal: Decimal
    ) -> None:
        with respx.mock:
            route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
            with pytest.raises(PineconeValueError, match="finite") as excinfo:
                index.documents.search(namespace=NS, top_k=5, score_by=[_dense(decimal)])
            assert not route.called
        assert str(excinfo.value).startswith("at score_by[0].values[0]: ")

    def test_decimal_in_fusion_beyond_float_range_names_its_path(self, index: Index) -> None:
        with respx.mock:
            route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
            with pytest.raises(PineconeValueError, match="finite") as excinfo:
                index.documents.search(
                    namespace=NS,
                    top_k=5,
                    score_by=[{**DENSE, "alias": "a"}],
                    fusion={"type": "rrf", "clauses": {"a": {"weight": Decimal("1e999")}}},
                )
            assert not route.called
        assert str(excinfo.value).startswith("at fusion.clauses.a.weight: ")


class TestSyncSearch:
    @respx.mock
    def test_decimal_clauses_and_fusion_are_sent_as_floats(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(
            namespace=NS,
            top_k=5,
            score_by=[{**DENSE, "alias": "a"}, {**SPARSE, "alias": "b"}],
            fusion=FUSION,
        )
        sent = json.loads(route.calls.last.request.content)
        assert sent["score_by"] == [{**DENSE_WIRE, "alias": "a"}, {**SPARSE_WIRE, "alias": "b"}]
        assert sent["fusion"] == FUSION_WIRE

    @respx.mock
    def test_decimal_filter_sends_nothing(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError, match=r"^at filter\.price\.\$eq: .*Decimal"):
            index.documents.search(namespace=NS, top_k=5, score_by=[DENSE], filter=DECIMAL_FILTER)
        assert not route.called

    @respx.mock
    def test_whole_number_indices_and_windows_are_sent_as_ints(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(
            namespace=NS,
            top_k=5,
            score_by=[{**INTEGRAL_SPARSE, "alias": "a"}],
            fusion=INTEGRAL_FUSION,
        )
        content = route.calls.last.request.content
        sent = json.loads(content)
        assert sent["score_by"] == [{**INTEGRAL_SPARSE_WIRE, "alias": "a"}]
        assert sent["fusion"] == INTEGRAL_FUSION_WIRE
        assert b'"indices":[3,7]' in content.replace(b" ", b"")
        assert b'"window":50' in content.replace(b" ", b"")


class TestAsyncSearch:
    @respx.mock
    async def test_decimal_clauses_and_fusion_are_sent_as_floats(
        self, async_index: AsyncIndex
    ) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(
            namespace=NS,
            top_k=5,
            score_by=[{**DENSE, "alias": "a"}, {**SPARSE, "alias": "b"}],
            fusion=FUSION,
        )
        sent = json.loads(route.calls.last.request.content)
        assert sent["score_by"] == [{**DENSE_WIRE, "alias": "a"}, {**SPARSE_WIRE, "alias": "b"}]
        assert sent["fusion"] == FUSION_WIRE

    @respx.mock
    async def test_decimal_filter_sends_nothing(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError, match=r"^at filter\.price\.\$eq: .*Decimal"):
            await async_index.documents.search(
                namespace=NS, top_k=5, score_by=[DENSE], filter=DECIMAL_FILTER
            )
        assert not route.called

    @respx.mock
    async def test_decimal_nan_sends_nothing(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeValueError, match=r"^at score_by\[0\]\.values\[0\]: .*finite"):
            await async_index.documents.search(
                namespace=NS, top_k=5, score_by=[_dense(Decimal("NaN"))]
            )
        assert not route.called

    @respx.mock
    async def test_whole_number_indices_and_windows_are_sent_as_ints(
        self, async_index: AsyncIndex
    ) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(
            namespace=NS,
            top_k=5,
            score_by=[{**INTEGRAL_SPARSE, "alias": "a"}],
            fusion=INTEGRAL_FUSION,
        )
        content = route.calls.last.request.content
        sent = json.loads(content)
        assert sent["score_by"] == [{**INTEGRAL_SPARSE_WIRE, "alias": "a"}]
        assert sent["fusion"] == INTEGRAL_FUSION_WIRE
        assert b'"indices":[3,7]' in content.replace(b" ", b"")
        assert b'"window":50' in content.replace(b" ", b"")
