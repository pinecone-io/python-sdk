"""documents.update and the document filters encode values exactly as upsert does.

The request builders converted the body with ``msgspec.to_builtins``, which
turns a ``Decimal`` or ``bytes`` into a string before the JSON encoder sees
it. An update then stored a number as text, and a ``Decimal`` delete filter
matched (and deleted) a document holding that text. Upsert refuses these
values with ``PineconeTypeError``; update, search, fetch and delete now do too,
and send ``datetime``/``date``/``time``/``UUID`` exactly as upsert sends them.
"""

from __future__ import annotations

import datetime
import decimal
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx
import orjson
import pytest
import respx

from pinecone import DenseVectorQuery
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import PineconeTypeError
from pinecone.index import Index

INDEX_HOST = "docvalues-index-abc123.svc.us-east-1-aws.pinecone.io"
NS = "ns"

REFUSED: list[Any] = [
    decimal.Decimal("9.75"),
    b"ab",
    bytearray(b"ab"),
    memoryview(b"ab"),
    datetime.timedelta(seconds=5),
]

ENCODED: list[Any] = [
    datetime.datetime(2026, 1, 2, 3, 4, 5),
    datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc),
    datetime.date(2026, 1, 2),
    datetime.time(3, 4, 5),
    uuid.UUID(int=1),
]

_SCORE_BY = [DenseVectorQuery(field="v", values=[0.1, 0.2])]

SyncCall = Callable[[Index, Any], Any]
AsyncCall = Callable[[AsyncIndex, Any], Awaitable[Any]]

SYNC_OPS: dict[str, tuple[SyncCall, str, Callable[[dict[str, Any]], Any]]] = {
    "update-documents": (
        lambda ix, v: ix.documents.update(namespace=NS, documents=[{"_id": "d", "price": v}]),
        "documents[0].price",
        lambda body: body["documents"][0]["price"],
    ),
    "update-set-fields": (
        lambda ix, v: ix.documents.update(
            namespace=NS, filter={"genre": {"$eq": "x"}}, set_fields={"price": v}
        ),
        "set_fields.price",
        lambda body: body["set_fields"]["price"],
    ),
    "update-filter": (
        lambda ix, v: ix.documents.update(
            namespace=NS, filter={"qty": {"$eq": v}}, set_fields={"seen": True}
        ),
        "filter.qty.$eq",
        lambda body: body["filter"]["qty"]["$eq"],
    ),
    "search-filter": (
        lambda ix, v: ix.documents.search(
            namespace=NS, score_by=_SCORE_BY, top_k=1, filter={"qty": {"$eq": v}}
        ),
        "filter.qty.$eq",
        lambda body: body["filter"]["qty"]["$eq"],
    ),
    "fetch-filter": (
        lambda ix, v: ix.documents.fetch(namespace=NS, filter={"qty": {"$eq": v}}),
        "filter.qty.$eq",
        lambda body: body["filter"]["qty"]["$eq"],
    ),
    "delete-filter": (
        lambda ix, v: ix.documents.delete(namespace=NS, filter={"dec": {"$in": [v]}}),
        "filter.dec.$in[0]",
        lambda body: body["filter"]["dec"]["$in"][0],
    ),
}

ASYNC_OPS: dict[str, AsyncCall] = {
    "update-documents": lambda ix, v: ix.documents.update(
        namespace=NS, documents=[{"_id": "d", "price": v}]
    ),
    "update-set-fields": lambda ix, v: ix.documents.update(
        namespace=NS, filter={"genre": {"$eq": "x"}}, set_fields={"price": v}
    ),
    "update-filter": lambda ix, v: ix.documents.update(
        namespace=NS, filter={"qty": {"$eq": v}}, set_fields={"seen": True}
    ),
    "search-filter": lambda ix, v: ix.documents.search(
        namespace=NS, score_by=_SCORE_BY, top_k=1, filter={"qty": {"$eq": v}}
    ),
    "fetch-filter": lambda ix, v: ix.documents.fetch(namespace=NS, filter={"qty": {"$eq": v}}),
    "delete-filter": lambda ix, v: ix.documents.delete(namespace=NS, filter={"dec": {"$in": [v]}}),
}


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


def _respond(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith(("/search", "/fetch")):
        body = {"matches": [], "documents": {}, "namespace": NS, "usage": {"read_units": 1}}
        return httpx.Response(200, json=body)
    return httpx.Response(202, json={})


def _mock_all() -> respx.Route:
    return respx.route(host=INDEX_HOST).mock(side_effect=_respond)


def _upsert_wire_value(index: Index, value: Any) -> Any:
    with respx.mock:
        route = respx.route(host=INDEX_HOST).mock(
            return_value=httpx.Response(200, json={"upserted_count": 1})
        )
        index.documents.upsert(namespace=NS, documents=[{"_id": "u", "x": value}])
        return orjson.loads(route.calls.last.request.content)["documents"][0]["x"]


@pytest.mark.parametrize("op", list(SYNC_OPS))
@pytest.mark.parametrize("value", REFUSED, ids=lambda v: type(v).__name__)
@respx.mock
def test_refuses_value_upsert_refuses(index: Index, op: str, value: Any) -> None:
    call, path, _ = SYNC_OPS[op]
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        call(index, value)
    assert excinfo.value.path == path
    assert f"value of type {type(value).__name__} is not JSON-serializable" in str(excinfo.value)
    assert not route.called


@pytest.mark.parametrize("op", list(ASYNC_OPS))
@pytest.mark.parametrize("value", REFUSED, ids=lambda v: type(v).__name__)
@respx.mock
async def test_async_refuses_value_upsert_refuses(
    async_index: AsyncIndex, op: str, value: Any
) -> None:
    _, path, _ = SYNC_OPS[op]
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        await ASYNC_OPS[op](async_index, value)
    assert excinfo.value.path == path
    assert f"value of type {type(value).__name__} is not JSON-serializable" in str(excinfo.value)
    assert not route.called


@pytest.mark.parametrize("value", REFUSED, ids=lambda v: type(v).__name__)
@respx.mock
def test_upsert_refuses_the_same_values(index: Index, value: Any) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError):
        index.documents.upsert(namespace=NS, documents=[{"_id": "u", "x": value}])
    assert not route.called


@pytest.mark.parametrize("op", list(SYNC_OPS))
@pytest.mark.parametrize("value", ENCODED, ids=repr)
def test_encodes_value_as_upsert_does(index: Index, op: str, value: Any) -> None:
    call, _, extract = SYNC_OPS[op]
    expected = _upsert_wire_value(index, value)
    with respx.mock:
        route = _mock_all()
        call(index, value)
        assert extract(orjson.loads(route.calls.last.request.content)) == expected


@pytest.mark.parametrize("op", list(ASYNC_OPS))
@pytest.mark.parametrize("value", ENCODED, ids=repr)
async def test_async_encodes_value_as_upsert_does(
    index: Index, async_index: AsyncIndex, op: str, value: Any
) -> None:
    _, _, extract = SYNC_OPS[op]
    expected = _upsert_wire_value(index, value)
    with respx.mock:
        route = _mock_all()
        await ASYNC_OPS[op](async_index, value)
        assert extract(orjson.loads(route.calls.last.request.content)) == expected


@respx.mock
def test_decimal_delete_filter_is_not_sent_as_a_string(index: Index) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        index.documents.delete(namespace=NS, filter={"dec": {"$eq": decimal.Decimal("1.10")}})
    assert excinfo.value.path == "filter.dec.$eq"
    assert not route.called


@respx.mock
async def test_async_decimal_delete_filter_is_not_sent_as_a_string(
    async_index: AsyncIndex,
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        await async_index.documents.delete(
            namespace=NS, filter={"dec": {"$eq": decimal.Decimal("1.10")}}
        )
    assert excinfo.value.path == "filter.dec.$eq"
    assert not route.called
