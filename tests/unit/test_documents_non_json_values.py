"""documents.update and the document filters encode values exactly as upsert does.

The request builders converted the body with ``msgspec.to_builtins``, which
turns a ``Decimal`` or ``bytes`` into a string before the JSON encoder sees
it. An update then stored a number as text, and a ``Decimal`` delete filter
matched (and deleted) a document holding that text. Upsert refuses these
values with ``PineconeTypeError``; update, search, fetch and delete now do too,
for any value the encoder can't write (an ``object()`` or ``complex``) as well,
and a dict that contains itself raises the same ``PineconeValueError``. They
send ``datetime``/``date``/``time``/``UUID`` exactly as upsert sends them.

``to_builtins`` also turns a ``set`` into a list, whatever ``builtin_types``
says. Update refuses a set in the values it writes, as upsert does, but a set
in a filter is still sent as a list.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx
import msgspec
import pytest
import respx

from pinecone import DenseVectorQuery, EmbedQuery, SparseValues
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError
from pinecone.index import Index

INDEX_HOST = "docvalues-index-abc123.svc.us-east-1-aws.pinecone.io"
NS = "ns"

REFUSED: list[Any] = [
    decimal.Decimal("9.75"),
    b"ab",
    bytearray(b"ab"),
    memoryview(b"ab"),
    datetime.timedelta(seconds=5),
    object(),
    complex(1, 2),
]

SETS: list[Any] = [{"a"}, frozenset({"a"})]
UPDATE_VALUE_OPS = ["update-documents", "update-set-fields"]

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
        return json.loads(route.calls.last.request.content)["documents"][0]["x"]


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
        assert extract(json.loads(route.calls.last.request.content)) == expected


_UTC = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
_UTC_ON_THE_WIRE = "2026-01-02T03:04:05+00:00"


def test_upsert_sends_a_utc_datetime_with_a_numeric_offset(index: Index) -> None:
    assert _upsert_wire_value(index, _UTC) == _UTC_ON_THE_WIRE


@pytest.mark.parametrize("op", list(SYNC_OPS))
def test_body_and_filter_send_a_utc_datetime_with_a_numeric_offset(index: Index, op: str) -> None:
    call, _, extract = SYNC_OPS[op]
    with respx.mock:
        route = _mock_all()
        call(index, _UTC)
        assert extract(json.loads(route.calls.last.request.content)) == _UTC_ON_THE_WIRE


@pytest.mark.parametrize("op", list(ASYNC_OPS))
async def test_async_body_and_filter_send_a_utc_datetime_with_a_numeric_offset(
    async_index: AsyncIndex, op: str
) -> None:
    _, _, extract = SYNC_OPS[op]
    with respx.mock:
        route = _mock_all()
        await ASYNC_OPS[op](async_index, _UTC)
        assert extract(json.loads(route.calls.last.request.content)) == _UTC_ON_THE_WIRE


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
        assert extract(json.loads(route.calls.last.request.content)) == expected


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


@dataclasses.dataclass
class _Tags:
    tags: Any


class _TagsStruct(msgspec.Struct):
    tags: Any


NESTED_SETS: list[Any] = [
    _Tags(tags={"a"}),
    _TagsStruct(tags=frozenset({"a"})),
    [_Tags(tags=[{"a"}])],
]
UPDATE_NESTED_SETS = [NESTED_SETS[0], NESTED_SETS[2]]
UPDATE_NESTED_PATHS = ["tags", "[0].tags[0]"]


@pytest.mark.parametrize(
    ("value", "suffix"),
    list(zip(UPDATE_NESTED_SETS, UPDATE_NESTED_PATHS)),
    ids=["dataclass", "list"],
)
@respx.mock
def test_refuses_set_nested_in_a_struct_or_dataclass(index: Index, value: Any, suffix: str) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        index.documents.update(namespace=NS, documents=[{"_id": "d", "meta": value}])
    expected = f"documents[0].meta.{suffix}" if suffix[0] != "[" else f"documents[0].meta{suffix}"
    assert excinfo.value.path == expected
    assert "is not JSON-serializable" in str(excinfo.value)
    assert not route.called


@pytest.mark.parametrize("value", UPDATE_NESTED_SETS, ids=["dataclass", "list"])
@respx.mock
async def test_async_refuses_set_nested_in_a_struct_or_dataclass(
    async_index: AsyncIndex, value: Any
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError):
        await async_index.documents.update(namespace=NS, documents=[{"_id": "d", "meta": value}])
    assert not route.called


@pytest.mark.parametrize("op", UPDATE_VALUE_OPS)
@pytest.mark.parametrize("value", SETS, ids=lambda v: type(v).__name__)
@respx.mock
def test_update_refuses_a_set_value_as_upsert_does(index: Index, op: str, value: Any) -> None:
    call, path, _ = SYNC_OPS[op]
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        call(index, value)
    assert excinfo.value.path == path
    assert f"value of type {type(value).__name__} is not JSON-serializable" in str(excinfo.value)
    assert not route.called


@pytest.mark.parametrize("op", UPDATE_VALUE_OPS)
@pytest.mark.parametrize("value", SETS, ids=lambda v: type(v).__name__)
@respx.mock
async def test_async_update_refuses_a_set_value_as_upsert_does(
    async_index: AsyncIndex, op: str, value: Any
) -> None:
    _, path, _ = SYNC_OPS[op]
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        await ASYNC_OPS[op](async_index, value)
    assert excinfo.value.path == path
    assert not route.called


SYNC_FILTER_OPS: dict[str, SyncCall] = {
    "update": lambda ix, f: ix.documents.update(namespace=NS, filter=f, set_fields={"seen": True}),
    "search": lambda ix, f: ix.documents.search(
        namespace=NS, score_by=_SCORE_BY, top_k=1, filter=f
    ),
    "fetch": lambda ix, f: ix.documents.fetch(namespace=NS, filter=f),
    "delete": lambda ix, f: ix.documents.delete(namespace=NS, filter=f),
}

ASYNC_FILTER_OPS: dict[str, AsyncCall] = {
    "update": lambda ix, f: ix.documents.update(namespace=NS, filter=f, set_fields={"seen": True}),
    "search": lambda ix, f: ix.documents.search(
        namespace=NS, score_by=_SCORE_BY, top_k=1, filter=f
    ),
    "fetch": lambda ix, f: ix.documents.fetch(namespace=NS, filter=f),
    "delete": lambda ix, f: ix.documents.delete(namespace=NS, filter=f),
}


@pytest.mark.parametrize("op", list(SYNC_FILTER_OPS))
@pytest.mark.parametrize("value", SETS, ids=lambda v: type(v).__name__)
@respx.mock
def test_set_in_a_filter_is_sent_as_a_list(index: Index, op: str, value: Any) -> None:
    route = _mock_all()
    SYNC_FILTER_OPS[op](index, {"genre": {"$in": type(value)(["drama"])}})
    body = json.loads(route.calls.last.request.content)
    assert body["filter"] == {"genre": {"$in": ["drama"]}}


@pytest.mark.parametrize("op", list(ASYNC_FILTER_OPS))
@pytest.mark.parametrize("value", SETS, ids=lambda v: type(v).__name__)
@respx.mock
async def test_async_set_in_a_filter_is_sent_as_a_list(
    async_index: AsyncIndex, op: str, value: Any
) -> None:
    route = _mock_all()
    await ASYNC_FILTER_OPS[op](async_index, {"genre": {"$in": type(value)(["drama"])}})
    body = json.loads(route.calls.last.request.content)
    assert body["filter"] == {"genre": {"$in": ["drama"]}}


def _circular() -> dict[str, Any]:
    loop: dict[str, Any] = {}
    loop["self"] = loop
    return loop


@respx.mock
def test_upsert_refuses_a_circular_value(index: Index) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError, match="more than 254 levels deep"):
        index.documents.upsert(namespace=NS, documents=[{"_id": "u", "x": _circular()}])
    assert not route.called


@pytest.mark.parametrize("op", list(SYNC_OPS))
@respx.mock
def test_refuses_circular_value_as_upsert_does(index: Index, op: str) -> None:
    call, _, _ = SYNC_OPS[op]
    route = _mock_all()
    with pytest.raises(PineconeValueError, match="more than 254 levels deep"):
        call(index, _circular())
    assert not route.called


@pytest.mark.parametrize("op", list(ASYNC_OPS))
@respx.mock
async def test_async_refuses_circular_value_as_upsert_does(
    async_index: AsyncIndex, op: str
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError, match="more than 254 levels deep"):
        await ASYNC_OPS[op](async_index, _circular())
    assert not route.called


_SPARSE = SparseValues(indices=[1], values=[0.5])


@pytest.mark.parametrize(
    ("call", "path"),
    [
        (
            lambda ix: ix.documents.update(
                namespace=NS, documents=[{"_id": "d", "sparse": _SPARSE, "price": object()}]
            ),
            "documents[0].price",
        ),
        (
            lambda ix: ix.documents.update(
                namespace=NS,
                filter={"genre": {"$eq": "x"}},
                set_fields={"sparse": _SPARSE, "price": complex(1, 2)},
            ),
            "set_fields.price",
        ),
    ],
    ids=["update-documents", "update-set-fields"],
)
@respx.mock
def test_refusal_names_the_bad_value_not_a_sparse_struct_beside_it(
    index: Index, call: Callable[[Index], Any], path: str
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        call(index)
    assert excinfo.value.path == path
    assert not route.called


@pytest.mark.parametrize(
    ("call", "path"),
    [
        (
            lambda ix: ix.documents.update(
                namespace=NS,
                documents=[{"_id": "d", "meta": {"sparse": _SPARSE, "price": object()}}],
            ),
            "documents[0].meta.price",
        ),
        (
            lambda ix: ix.documents.update(
                namespace=NS,
                filter={"genre": {"$eq": "x"}},
                set_fields={"meta": {"sparse": _SPARSE, "price": complex(1, 2)}},
            ),
            "set_fields.meta.price",
        ),
        (
            lambda ix: ix.documents.search(
                namespace=NS,
                top_k=1,
                score_by=[EmbedQuery(field="body", query="q", parameters={"x": object()})],
            ),
            "score_by[0].parameters.x",
        ),
        (
            lambda ix: ix.documents.search(
                namespace=NS,
                top_k=1,
                score_by=[EmbedQuery(field="body", query="q", parameters={"x": 1})],
                filter={"qty": {"$eq": object()}},
            ),
            "filter.qty.$eq",
        ),
    ],
    ids=["update-documents", "update-set-fields", "search-clause", "search-filter"],
)
@respx.mock
def test_refusal_names_the_bad_value_past_a_struct_on_its_path(
    index: Index, call: Callable[[Index], Any], path: str
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        call(index)
    assert excinfo.value.path == path
    assert not route.called


@respx.mock
def test_search_refuses_a_circular_value_inside_a_clause(index: Index) -> None:
    route = _mock_all()
    clause = EmbedQuery(field="body", query="q", parameters={"x": _circular()})
    with pytest.raises(PineconeValueError, match="more than 254 levels deep"):
        index.documents.search(namespace=NS, top_k=1, score_by=[clause])
    assert not route.called


@respx.mock
async def test_async_refusal_names_the_bad_value_inside_a_clause(
    async_index: AsyncIndex,
) -> None:
    route = _mock_all()
    clause = EmbedQuery(field="body", query="q", parameters={"x": object()})
    with pytest.raises(PineconeTypeError) as excinfo:
        await async_index.documents.search(namespace=NS, top_k=1, score_by=[clause])
    assert excinfo.value.path == "score_by[0].parameters.x"
    assert not route.called


def test_update_sends_sparse_struct_as_upsert_does(index: Index) -> None:
    expected = _upsert_wire_value(index, _SPARSE)
    with respx.mock:
        route = _mock_all()
        index.documents.update(
            namespace=NS, filter={"genre": {"$eq": "x"}}, set_fields={"sparse": _SPARSE}
        )
        index.documents.update(namespace=NS, documents=[{"_id": "d", "sparse": _SPARSE}])
        set_body, doc_body = (json.loads(c.request.content) for c in route.calls)
    assert set_body["set_fields"]["sparse"] == expected
    assert doc_body["documents"][0]["sparse"] == expected


@pytest.mark.parametrize(
    ("sparse", "inner"),
    [
        (SparseValues(indices=[1], values=[decimal.Decimal("0.5")]), "values[0]"),  # type: ignore[list-item]
        (SparseValues(indices=[object()], values=[0.5]), "indices[0]"),  # type: ignore[list-item]
    ],
    ids=["decimal-value", "object-index"],
)
@pytest.mark.parametrize(
    ("call", "prefix"),
    [
        (
            lambda ix, sparse: ix.documents.update(
                namespace=NS, documents=[{"_id": "d", "sparse": sparse}]
            ),
            "documents[0].sparse",
        ),
        (
            lambda ix, sparse: ix.documents.update(
                namespace=NS, filter={"genre": {"$eq": "x"}}, set_fields={"sparse": sparse}
            ),
            "set_fields.sparse",
        ),
        (
            lambda ix, sparse: ix.documents.upsert(
                namespace=NS, documents=[{"_id": "d", "sparse": sparse}]
            ),
            "documents[0].sparse",
        ),
    ],
    ids=["update-documents", "update-set-fields", "upsert"],
)
@respx.mock
def test_refusal_names_the_bad_value_inside_a_sparse_struct(
    index: Index,
    call: Callable[[Index, SparseValues], Any],
    prefix: str,
    sparse: SparseValues,
    inner: str,
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        call(index, sparse)
    assert excinfo.value.path == f"{prefix}.{inner}"
    assert not route.called


@pytest.mark.parametrize(
    ("sparse", "inner"),
    [
        (SparseValues(indices=[1], values=[decimal.Decimal("0.5")]), "values[0]"),  # type: ignore[list-item]
        (SparseValues(indices=[object()], values=[0.5]), "indices[0]"),  # type: ignore[list-item]
    ],
    ids=["decimal-value", "object-index"],
)
@respx.mock
async def test_async_upsert_refusal_names_the_bad_value_inside_a_sparse_struct(
    async_index: AsyncIndex, sparse: SparseValues, inner: str
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        await async_index.documents.upsert(namespace=NS, documents=[{"_id": "d", "sparse": sparse}])
    assert excinfo.value.path == f"documents[0].sparse.{inner}"
    assert not route.called


def _and_filter(value: Any) -> dict[str, Any]:
    return {"$and": [{"when": {"$eq": value}}, {"bad": {"$eq": object()}}]}


_AFTER_ENCODED: dict[str, tuple[Callable[[Index, Any], Any], str]] = {
    "upsert": (
        lambda ix, v: ix.documents.upsert(
            namespace=NS, documents=[{"_id": "d", "when": v, "bad": object()}]
        ),
        "documents[0].bad",
    ),
    "update-documents": (
        lambda ix, v: ix.documents.update(
            namespace=NS, documents=[{"_id": "d", "when": v, "bad": object()}]
        ),
        "documents[0].bad",
    ),
    "update-set-fields": (
        lambda ix, v: ix.documents.update(
            namespace=NS, filter={"genre": {"$eq": "x"}}, set_fields={"when": v, "bad": object()}
        ),
        "set_fields.bad",
    ),
    "update-filter": (
        lambda ix, v: ix.documents.update(
            namespace=NS, filter=_and_filter(v), set_fields={"seen": True}
        ),
        "filter.$and[1].bad.$eq",
    ),
    "search-filter": (
        lambda ix, v: ix.documents.search(
            namespace=NS, score_by=_SCORE_BY, top_k=1, filter=_and_filter(v)
        ),
        "filter.$and[1].bad.$eq",
    ),
    "search-clause": (
        lambda ix, v: ix.documents.search(
            namespace=NS,
            top_k=1,
            score_by=[EmbedQuery(field="body", query="q", parameters={"when": v, "bad": object()})],
        ),
        "score_by[0].parameters.bad",
    ),
    "fetch-filter": (
        lambda ix, v: ix.documents.fetch(namespace=NS, filter=_and_filter(v)),
        "filter.$and[1].bad.$eq",
    ),
    "delete-filter": (
        lambda ix, v: ix.documents.delete(namespace=NS, filter=_and_filter(v)),
        "filter.$and[1].bad.$eq",
    ),
}


@pytest.mark.parametrize("value", ENCODED, ids=repr)
@pytest.mark.parametrize("op", list(_AFTER_ENCODED))
@respx.mock
def test_refusal_names_the_bad_value_not_an_encodable_one_before_it(
    index: Index, op: str, value: Any
) -> None:
    call, path = _AFTER_ENCODED[op]
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        call(index, value)
    assert excinfo.value.path == path
    assert not route.called


@respx.mock
async def test_async_refusal_names_the_bad_value_not_an_encodable_one_before_it(
    async_index: AsyncIndex,
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        await async_index.documents.upsert(
            namespace=NS, documents=[{"_id": "d", "when": uuid.UUID(int=1), "bad": object()}]
        )
    assert excinfo.value.path == "documents[0].bad"
    with pytest.raises(PineconeTypeError) as excinfo:
        await async_index.documents.update(
            namespace=NS,
            filter={"genre": {"$eq": "x"}},
            set_fields={"when": datetime.date(2026, 1, 2), "bad": object()},
        )
    assert excinfo.value.path == "set_fields.bad"
    assert not route.called


@respx.mock
def test_refusal_still_names_a_time_with_a_timezone(index: Index) -> None:
    route = _mock_all()
    aware = datetime.time(3, 4, 5, tzinfo=datetime.timezone.utc)
    with pytest.raises(PineconeTypeError) as excinfo:
        index.documents.upsert(namespace=NS, documents=[{"_id": "d", "when": aware}])
    assert excinfo.value.path == "documents[0].when"
    assert not route.called


class _DateTimeSubclass(datetime.datetime):
    pass


class _DateSubclass(datetime.date):
    pass


class _UUIDSubclass(uuid.UUID):
    pass


@pytest.mark.parametrize(
    "value",
    [
        _DateTimeSubclass(2026, 1, 2, 3, 4, 5),
        _DateSubclass(2026, 1, 2),
        _UUIDSubclass(int=1),
    ],
    ids=lambda v: type(v).__name__,
)
@respx.mock
def test_refusal_still_names_a_subclass_of_an_encodable_type(index: Index, value: Any) -> None:
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        index.documents.upsert(namespace=NS, documents=[{"_id": "d", "when": value}])
    assert excinfo.value.path == "documents[0].when"
    assert not route.called


@respx.mock
def test_refusal_still_names_a_pandas_timestamp(index: Index) -> None:
    pd = pytest.importorskip("pandas")
    route = _mock_all()
    with pytest.raises(PineconeTypeError) as excinfo:
        index.documents.upsert(
            namespace=NS, documents=[{"_id": "d", "when": pd.Timestamp("2020-01-01")}]
        )
    assert excinfo.value.path == "documents[0].when"
    assert not route.called
