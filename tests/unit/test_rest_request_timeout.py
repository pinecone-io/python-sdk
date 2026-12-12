"""A REST call's per-call ``timeout=`` is checked before anything is sent.

A value that isn't a number raises ``PineconeTypeError``; zero, a negative number
or NaN raises ``PineconeValueError``. Each case asserts that no request went out,
on the sync and async clients alike. Forms that worked before the check existed
(``True``, an httpx-style tuple, any real number) still send, and infinity means
no deadline.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from typing import Any

import httpx
import pytest
import respx

from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError
from pinecone.index import Index

HOST = "vectors-index-abc123.svc.us-east-1-aws.pinecone.io"
BASE_URL = f"https://{HOST}"
VECTORS = [("v1", [0.1, 0.2]), ("v2", [0.3, 0.4])]

WRONG_TYPES: list[Any] = ["5", b"5", Decimal(5), [5], object()]
OUT_OF_RANGE: list[float] = [False, 0, 0.0, -1, -0.5, float("nan"), float("-inf"), -(10**400)]

_CALLS: dict[str, Callable[..., Any]] = {
    "query": lambda i, **kw: i.query(vector=[0.1, 0.2], top_k=1, **kw),
    "fetch": lambda i, **kw: i.fetch(ids=["v1"], **kw),
    "upsert": lambda i, **kw: i.upsert(vectors=VECTORS, **kw),
    "upsert_batched": lambda i, **kw: i.upsert(
        vectors=VECTORS, batch_size=1, show_progress=False, **kw
    ),
    "delete": lambda i, **kw: i.delete(ids=["v1"], **kw),
    "update": lambda i, **kw: i.update(id="v1", values=[0.1, 0.2], **kw),
    "describe_index_stats": lambda i, **kw: i.describe_index_stats(**kw),
    "list_paginated": lambda i, **kw: i.list_paginated(**kw),
    "describe_namespace": lambda i, **kw: i.describe_namespace(name="ns", **kw),
    "delete_namespace": lambda i, **kw: i.delete_namespace(name="ns", **kw),
    "list_namespaces_paginated": lambda i, **kw: i.list_namespaces_paginated(**kw),
    "documents.fetch": lambda i, **kw: i.documents.fetch(namespace="ns", ids=["d1"], **kw),
    "documents.batch_upsert": lambda i, **kw: i.documents.batch_upsert(
        namespace="ns", documents=[{"_id": "d1"}], show_progress=False, **kw
    ),
}


@pytest.fixture
def index() -> Iterator[Index]:
    client = Index(host=HOST, api_key="test-key")
    yield client
    client.close()


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=HOST, api_key="test-key")
    yield client
    await client.close()


def _sync_refused(index: Index, method: str, value: Any, error: type[Exception]) -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.route().mock(return_value=httpx.Response(200, json={}))
        with pytest.raises(error, match=r"^timeout must be"):
            _CALLS[method](index, timeout=value)
    assert len(route.calls) == 0


async def _async_refused(
    index: AsyncIndex, method: str, value: Any, error: type[Exception]
) -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.route().mock(return_value=httpx.Response(200, json={}))
        with pytest.raises(error, match=r"^timeout must be"):
            await _CALLS[method](index, timeout=value)
    assert len(route.calls) == 0


@pytest.mark.parametrize("method", sorted(_CALLS))
@pytest.mark.parametrize("value", WRONG_TYPES, ids=lambda v: type(v).__name__)
class TestWrongType:
    def test_sync(self, index: Index, method: str, value: Any) -> None:
        _sync_refused(index, method, value, PineconeTypeError)

    async def test_async(self, async_index: AsyncIndex, method: str, value: Any) -> None:
        await _async_refused(async_index, method, value, PineconeTypeError)


@pytest.mark.parametrize("method", sorted(_CALLS))
@pytest.mark.parametrize("value", OUT_OF_RANGE, ids=repr)
class TestOutOfRange:
    def test_sync(self, index: Index, method: str, value: float) -> None:
        _sync_refused(index, method, value, PineconeValueError)

    async def test_async(self, async_index: AsyncIndex, method: str, value: float) -> None:
        await _async_refused(async_index, method, value, PineconeValueError)


def test_message_names_the_type_and_value(index: Index) -> None:
    with pytest.raises(PineconeTypeError, match=r"^timeout must be a number of seconds, got str$"):
        index.query(vector=[0.1, 0.2], top_k=1, timeout="5")  # type: ignore[arg-type]
    with pytest.raises(
        PineconeValueError, match=r"^timeout must be a positive number of seconds, got -1$"
    ):
        index.query(vector=[0.1, 0.2], top_k=1, timeout=-1)


QUERY_OK = {"matches": [], "namespace": ""}


ACCEPTED: list[tuple[Any, float | None]] = [
    (None, 30.0),
    (5, 5),
    (0.25, 0.25),
    (Fraction(1, 4), 0.25),
    (httpx.Timeout(3.0), 3.0),
    (True, 1.0),
    ((5, 6, 7, 8), 6),
    (float("inf"), None),
    (10**400, None),
]


@pytest.mark.parametrize(("value", "read"), ACCEPTED, ids=repr)
class TestAcceptedValuesSend:
    @respx.mock
    def test_sync(self, index: Index, value: Any, read: float | None) -> None:
        route = respx.post(f"{BASE_URL}/query").mock(
            return_value=httpx.Response(200, json=QUERY_OK)
        )
        index.query(vector=[0.1, 0.2], top_k=1, timeout=value)
        assert len(route.calls) == 1
        assert route.calls[0].request.extensions["timeout"]["read"] == read

    @respx.mock
    async def test_async(self, async_index: AsyncIndex, value: Any, read: float | None) -> None:
        route = respx.post(f"{BASE_URL}/query").mock(
            return_value=httpx.Response(200, json=QUERY_OK)
        )
        await async_index.query(vector=[0.1, 0.2], top_k=1, timeout=value)
        assert len(route.calls) == 1
        assert route.calls[0].request.extensions["timeout"]["read"] == read


def test_fraction_reaches_httpx_as_float(index: Index) -> None:
    with respx.mock() as router:
        route = router.post(f"{BASE_URL}/query").mock(
            return_value=httpx.Response(200, json=QUERY_OK)
        )
        index.query(vector=[0.1, 0.2], top_k=1, timeout=Fraction(5))  # type: ignore[arg-type]
    assert type(route.calls[0].request.extensions["timeout"]["read"]) is float


_NO_DEADLINE = {"connect": None, "read": None, "write": None, "pool": None}
_ANY_OK = {"upsertedCount": 0, "documents": {}, "namespace": "ns", "usage": {"read_units": 1}}


@pytest.mark.parametrize("method", sorted(_CALLS))
class TestInfinityMeansNoDeadline:
    def test_sync(self, index: Index, method: str) -> None:
        with respx.mock(assert_all_called=False) as router:
            route = router.route().mock(return_value=httpx.Response(200, json=_ANY_OK))
            _CALLS[method](index, timeout=float("inf"))
        assert route.calls
        assert all(c.request.extensions["timeout"] == _NO_DEADLINE for c in route.calls)

    async def test_async(self, async_index: AsyncIndex, method: str) -> None:
        with respx.mock(assert_all_called=False) as router:
            route = router.route().mock(return_value=httpx.Response(200, json=_ANY_OK))
            await _CALLS[method](async_index, timeout=float("inf"))
        assert route.calls
        assert all(c.request.extensions["timeout"] == _NO_DEADLINE for c in route.calls)
