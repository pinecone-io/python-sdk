"""Search converts ``tolist()`` values only in ``score_by`` clauses and ``fusion``.

A numpy value in ``filter`` is refused before anything is sent, with the same error
``fetch`` raises for it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import numpy as np
import pytest
import respx

from pinecone._internal.documents_helpers import (
    _build_fetch_documents_body,
    _build_search_documents_body,
)
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import PineconeTypeError
from pinecone.index import Index

INDEX_HOST = "numpy-scope-abc123.svc.us-east-1-aws.pinecone.io"
NS = "articles-en"
SEARCH_URL = f"https://{INDEX_HOST}/namespaces/{NS}/documents/search"
SEARCH_OK = {"matches": [], "namespace": NS, "usage": {"read_units": 1}}

DENSE = {"type": "dense_vector", "field": "v", "values": np.array([0.25, 0.5])}
DENSE_WIRE = {"type": "dense_vector", "field": "v", "values": [0.25, 0.5]}
NUMPY_FILTER = {"year": {"$eq": np.int64(2020)}}


def _search(**kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"score_by": [DENSE], "top_k": 5, "include_fields": None}
    args.update(kwargs)
    args.setdefault("filter", None)
    return _build_search_documents_body(**args)


def _fetch_error(filter: dict[str, Any]) -> str:
    with pytest.raises(PineconeTypeError) as excinfo:
        _build_fetch_documents_body(
            ids=None, filter=filter, include_fields=None, pagination_token=None, limit=None
        )
    return str(excinfo.value)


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
    @pytest.mark.parametrize(
        "filter",
        [
            NUMPY_FILTER,
            {"year": {"$in": np.array([2020, 2021])}},
            {"$and": [{"score": {"$gte": np.float32(0.5)}}]},
        ],
        ids=["scalar", "array", "nested"],
    )
    def test_numpy_in_filter_raises_as_on_fetch(self, filter: dict[str, Any]) -> None:
        with pytest.raises(PineconeTypeError) as excinfo:
            _search(filter=filter)
        assert str(excinfo.value) == _fetch_error(filter)

    def test_error_names_the_filter_path_beside_a_numpy_clause(self) -> None:
        with pytest.raises(PineconeTypeError, match=r"^at filter\.year\.\$eq: "):
            _search(filter=NUMPY_FILTER)

    def test_numpy_array_in_a_dict_clause_is_sent_with_a_plain_filter(self) -> None:
        body = _search(filter={"year": {"$eq": 2020}})
        assert body["score_by"] == [DENSE_WIRE]
        assert body["filter"] == {"year": {"$eq": 2020}}

    def test_numpy_scalars_in_a_dict_fusion_are_sent(self) -> None:
        fusion = {
            "type": "rrf",
            "rank_constant": np.int64(30),
            "clauses": {"a": {"weight": np.float64(2.0)}},
        }
        body = _search(score_by=[{**DENSE, "alias": "a"}], fusion=fusion)
        assert json.loads(json.dumps(body["fusion"])) == {
            "type": "rrf",
            "rank_constant": 30,
            "clauses": {"a": {"weight": 2.0}},
        }

    def test_caller_dicts_are_not_changed(self) -> None:
        clause = dict(DENSE)
        _search(score_by=[clause])
        assert isinstance(clause["values"], np.ndarray)


class TestSyncSearch:
    @respx.mock
    def test_numpy_filter_sends_nothing(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError, match=r"filter\.year\.\$eq"):
            index.documents.search(namespace=NS, top_k=5, score_by=[DENSE], filter=NUMPY_FILTER)
        assert not route.called

    @respx.mock
    def test_numpy_dict_clause_is_sent(self, index: Index) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        index.documents.search(namespace=NS, top_k=5, score_by=[DENSE])
        assert json.loads(route.calls.last.request.content)["score_by"] == [DENSE_WIRE]


class TestAsyncSearch:
    @respx.mock
    async def test_numpy_filter_sends_nothing(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        with pytest.raises(PineconeTypeError, match=r"filter\.year\.\$eq"):
            await async_index.documents.search(
                namespace=NS, top_k=5, score_by=[DENSE], filter=NUMPY_FILTER
            )
        assert not route.called

    @respx.mock
    async def test_numpy_dict_clause_is_sent(self, async_index: AsyncIndex) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_OK))
        await async_index.documents.search(namespace=NS, top_k=5, score_by=[DENSE])
        assert json.loads(route.calls.last.request.content)["score_by"] == [DENSE_WIRE]


_WITHOUT_NUMPY = textwrap.dedent(
    """
    import json
    import sys

    sys.modules["numpy"] = None
    try:
        import numpy  # noqa: F401
    except ImportError:
        pass
    else:
        raise SystemExit("numpy is still importable")

    from pinecone._internal.documents_helpers import _build_search_documents_body
    from pinecone.errors.exceptions import PineconeTypeError

    class Array:
        def __init__(self, items):
            self.items = items

        def tolist(self):
            return list(self.items)

    def build(filter):
        return _build_search_documents_body(
            score_by=[{"type": "dense_vector", "field": "v", "values": Array([0.25, 0.5])}],
            top_k=5,
            include_fields=None,
            filter=filter,
        )

    body = build(None)
    try:
        build({"year": {"$in": Array([2020])}})
    except PineconeTypeError as exc:
        refused = str(exc)
    else:
        refused = None
    print(json.dumps({"score_by": body["score_by"], "refused": refused}))
    """
)


def test_scoping_holds_without_numpy() -> None:
    result = subprocess.run(  # noqa: S603 — fixed argv, sys.executable is trusted
        [sys.executable, "-c", _WITHOUT_NUMPY], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["score_by"] == [DENSE_WIRE]
    assert out["refused"] is not None
    assert out["refused"].startswith("at filter.year.$in: ")
