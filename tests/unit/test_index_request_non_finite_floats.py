"""Index create, configure and restore refuse NaN and infinity, and send valid bodies as before."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone.errors.exceptions import ApiError, PineconeValueError

HOST = "https://api.test.pinecone.io"
SCHEMA = {"fields": {"v": {"type": "dense_vector", "dimension": 3, "metric": "cosine"}}}

Call = Callable[[Any, dict[str, Any]], Any]

CALLS: dict[str, Call] = {
    "create": lambda pc, rc: pc.indexes.create(
        name="a", schema=SCHEMA, read_capacity=rc, timeout=-1
    ),
    "configure": lambda pc, rc: pc.indexes.configure("a", read_capacity=rc),
    "restore": lambda pc, rc: pc.create_index_from_backup(
        name="a", backup_id="b", read_capacity=rc, timeout=-1
    ),
}
BODIES = {
    "create": b'{"schema":{"fields":{"v":{"type":"dense_vector","dimension":3,"metric":"cosine"}}},'
    b'"name":"a","read_capacity":{"mode":"Dedicated","dedicated":{"shards":2}}}',
    "configure": b'{"read_capacity":{"mode":"Dedicated","dedicated":{"shards":2}}}',
    "restore": b'{"name":"a","read_capacity":{"mode":"Dedicated","dedicated":{"shards":2}}}',
}


def _read_capacity(shards: float) -> dict[str, Any]:
    return {"mode": "Dedicated", "dedicated": {"shards": shards}}


async def _call_sync(call: Call, read_capacity: dict[str, Any]) -> None:
    with Pinecone(api_key="k", host=HOST) as pc:
        call(pc, read_capacity)


async def _call_async(call: Call, read_capacity: dict[str, Any]) -> None:
    async with AsyncPinecone(api_key="k", host=HOST) as pc:
        await call(pc, read_capacity)


@pytest.fixture(params=[_call_sync, _call_async], ids=["sync", "async"])
def send(request: pytest.FixtureRequest) -> Any:
    return request.param


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("operation", CALLS)
async def test_a_non_finite_float_is_refused_and_nothing_is_sent(
    send: Any, operation: str, value: float
) -> None:
    with respx.mock(assert_all_called=False) as router:
        router.route().mock(return_value=httpx.Response(400, json={}))
        with pytest.raises(PineconeValueError, match=r"^at read_capacity\.dedicated\.shards: "):
            await send(CALLS[operation], _read_capacity(value))
    assert not router.calls


@pytest.mark.parametrize("operation", CALLS)
async def test_a_valid_body_is_sent_byte_for_byte(send: Any, operation: str) -> None:
    with respx.mock() as router:
        router.route().mock(return_value=httpx.Response(400, json={}))
        with pytest.raises(ApiError):
            await send(CALLS[operation], _read_capacity(2))
        assert router.calls.last.request.content == BODIES[operation]
