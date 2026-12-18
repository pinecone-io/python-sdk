"""Property tests for halve-and-resend against a server with a byte cap.

The fakes here reject any request whose encoded body is over a byte cap, the
way the server rejects an upsert over its size limit, and accept anything
under it. For any mix of item sizes, any cap and any batch size, a batched
upsert must:

- land every item that fits on its own exactly once, with no duplicates;
- fail only items too large to fit even alone, each on its own;
- send at most ``2n - 1`` requests for a batch of ``n`` items;
- never split a 400 that is not a size rejection;
- record pieces not yet sent as ``unsent`` once ``total_timeout`` expires.

The first group drives ``send_halving`` and ``send_halving_async`` directly;
the second drives ``Index``, ``AsyncIndex`` and ``GrpcIndex`` ``upsert`` end to
end against the same kind of fake.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from pinecone._internal.bulk import get_registry
from pinecone._internal.bulk.classify import DISPOSITION_REJECTED, DISPOSITION_UNSENT
from pinecone._internal.bulk.split import send_halving, send_halving_async
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import ApiError
from pinecone.grpc import GrpcIndex
from pinecone.index import Index
from tests.unit.json_reference import reference_dumps

HOST = "size-prop-idx.svc.us-east-1-aws.pinecone.io"
UPSERT_URL = f"https://{HOST}/vectors/upsert"
SIZE_MESSAGE = (
    "Request size 3MB exceeds the maximum supported size of 2MB. "
    "Split the upsert into smaller batches."
)
OTHER_400 = "Vector dimension 2 does not match the dimension of the index 3"


@pytest.fixture(autouse=True)
def _fresh_registry() -> Iterator[None]:
    get_registry()._reset()
    yield
    get_registry()._reset()


def _size_error() -> ApiError:
    return ApiError(SIZE_MESSAGE, status_code=400, code="INVALID_ARGUMENT")


# --- send_halving / send_halving_async -------------------------------------

_sizes = st.lists(st.integers(min_value=1, max_value=100), min_size=1, max_size=64)
_caps = st.integers(min_value=1, max_value=400)


def _items(sizes: list[int]) -> list[dict[str, Any]]:
    return [{"id": f"i-{n}", "size": size} for n, size in enumerate(sizes)]


class _ByteCapOp:
    """Accepts a piece whose total size is within ``cap``; rejects it for size otherwise."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.calls = 0
        self.landed: list[str] = []

    def __call__(self, piece: list[dict[str, Any]]) -> int:
        self.calls += 1
        if sum(item["size"] for item in piece) > self.cap:
            raise _size_error()
        self.landed.extend(item["id"] for item in piece)
        return len(piece)


def _check_capped_outcome(
    items: list[dict[str, Any]], cap: int, op: _ByteCapOp, outcome: Any
) -> None:
    landed = Counter(op.landed)
    assert all(count == 1 for count in landed.values()), "an item landed twice"

    fits = {item["id"] for item in items if item["size"] <= cap}
    too_big = {item["id"] for item in items if item["size"] > cap}
    assert set(landed) == fits
    assert outcome.sent_item_count == len(fits)

    for piece, exc, disposition in outcome.failures:
        assert len(piece) == 1, "a multi-item piece failed instead of splitting"
        assert disposition == DISPOSITION_REJECTED
        assert isinstance(exc, ApiError)
    assert {piece[0]["id"] for piece, _, _ in outcome.failures} == too_big
    assert len(outcome.failures) == len(too_big)

    assert op.calls <= 2 * len(items) - 1


@given(sizes=_sizes, cap=_caps)
def test_send_halving_lands_what_fits_once_and_fails_only_single_oversize_items(
    sizes: list[int], cap: int
) -> None:
    items = _items(sizes)
    op = _ByteCapOp(cap)
    outcome = send_halving(op, items, split=True)
    _check_capped_outcome(items, cap, op, outcome)


@given(sizes=_sizes, cap=_caps)
def test_send_halving_async_lands_what_fits_once_and_fails_only_single_oversize_items(
    sizes: list[int], cap: int
) -> None:
    items = _items(sizes)
    op = _ByteCapOp(cap)

    async def operation(piece: list[dict[str, Any]]) -> int:
        await asyncio.sleep(0)
        return op(piece)

    outcome = asyncio.run(send_halving_async(operation, items, split=True))
    _check_capped_outcome(items, cap, op, outcome)


@given(sizes=_sizes, status=st.sampled_from([400, 409, 422, 500]))
def test_a_non_size_rejection_is_never_split(sizes: list[int], status: int) -> None:
    items = _items(sizes)
    calls: list[int] = []

    def operation(piece: list[dict[str, Any]]) -> None:
        calls.append(len(piece))
        raise ApiError(OTHER_400, status_code=status)

    outcome = send_halving(operation, items, split=True)

    assert calls == [len(items)]
    assert len(outcome.failures) == 1
    piece, _, disposition = outcome.failures[0]
    assert piece == items
    assert disposition == DISPOSITION_REJECTED


@given(sizes=_sizes, cap=_caps, calls_before_expiry=st.integers(min_value=0, max_value=20))
def test_an_expired_total_timeout_leaves_remaining_pieces_unsent(
    sizes: list[int], cap: int, calls_before_expiry: int
) -> None:
    items = _items(sizes)
    op = _ByteCapOp(cap)
    outcome = send_halving(op, items, split=True, expired=lambda: op.calls >= calls_before_expiry)

    landed = Counter(op.landed)
    assert all(count == 1 for count in landed.values())

    accounted: list[str] = list(op.landed)
    for piece, exc, disposition in outcome.failures:
        accounted.extend(item["id"] for item in piece)
        if disposition == DISPOSITION_UNSENT:
            assert "total_timeout expired" in str(exc)
        else:
            assert disposition == DISPOSITION_REJECTED
            assert len(piece) == 1
    # Every item is in exactly one place: landed, rejected, or unsent.
    assert sorted(accounted) == sorted(item["id"] for item in items)
    # Once expired, no further request goes out.
    assert op.calls <= max(1, calls_before_expiry)


# --- through Index / AsyncIndex / GrpcIndex upsert ------------------------

_dims = st.lists(st.integers(min_value=1, max_value=24), min_size=1, max_size=60)
_batch_sizes = st.integers(min_value=1, max_value=60)
_byte_caps = st.integers(min_value=150, max_value=1500)

_PROPERTY_SETTINGS = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


def _vectors(dims: list[int]) -> list[dict[str, Any]]:
    return [{"id": f"v-{n}", "values": [0.5] * dim} for n, dim in enumerate(dims)]


class _ByteCappedServer:
    """A REST upsert route that rejects any request body over ``cap`` bytes."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.requests = 0
        self.landed: list[str] = []
        self.rejected_alone: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        vectors = json.loads(request.content)["vectors"]
        if len(request.content) > self.cap:
            if len(vectors) == 1:
                self.rejected_alone.add(vectors[0]["id"])
            return httpx.Response(400, json={"code": 3, "message": SIZE_MESSAGE, "details": []})
        self.landed.extend(v["id"] for v in vectors)
        return httpx.Response(200, json={"upsertedCount": len(vectors)})


class _ByteCappedChannel:
    """A gRPC channel that raises the size rejection for any request over ``cap`` bytes."""

    def __init__(self) -> None:
        self.reset(cap=0)

    def reset(self, cap: int) -> None:
        self.cap = cap
        self.requests = 0
        self.landed: list[str] = []
        self.rejected_alone: set[str] = set()

    def upsert(self, vectors: list[dict[str, Any]], namespace: Any, **_: Any) -> dict[str, Any]:
        self.requests += 1
        if len(reference_dumps(vectors)) > self.cap:
            if len(vectors) == 1:
                self.rejected_alone.add(vectors[0]["id"])
            raise _size_error()
        self.landed.extend(v["id"] for v in vectors)
        return {"upserted_count": len(vectors)}


@pytest.fixture(scope="module")
def property_index(hermetic_pinecone_env_module: None) -> Iterator[Index]:
    """One client for every example: building one per example is setup, not the property."""
    client = Index(host=HOST, api_key="test-key")
    yield client
    client.close()


@pytest.fixture(scope="module")
def property_loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    yield loop
    loop.run_until_complete(loop.shutdown_asyncgens())
    loop.close()


@pytest.fixture(scope="module")
def property_async_index(
    property_loop: asyncio.AbstractEventLoop, hermetic_pinecone_env_module: None
) -> Iterator[AsyncIndex]:
    """One client on the loop every example runs on, with its transport built up front."""
    client = AsyncIndex(host=HOST, api_key="test-key")

    async def build_transport() -> None:
        client._http._ensure_client()

    property_loop.run_until_complete(build_transport())
    yield client
    property_loop.run_until_complete(client.close())


@pytest.fixture(scope="module")
def property_channel() -> _ByteCappedChannel:
    return _ByteCappedChannel()


@pytest.fixture(scope="module")
def property_grpc_index(
    property_channel: _ByteCappedChannel, hermetic_pinecone_env_module: None
) -> GrpcIndex:
    module = MagicMock()
    module.GrpcChannel.return_value = property_channel
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        return GrpcIndex(host=HOST, api_key="test-key")


def _check_upsert(response: Any, fake: Any, vectors: list[dict[str, Any]], batch_size: int) -> None:
    ids = [v["id"] for v in vectors]
    landed = Counter(fake.landed)
    assert all(count == 1 for count in landed.values()), "a vector landed twice"

    failed = [item["id"] for item in response.failed_items]
    assert sorted(failed) == sorted(fake.rejected_alone), "a vector failed that fit on its own"
    assert all(len(error.items) == 1 for error in response.errors)
    assert sorted([*landed, *failed]) == sorted(ids)
    assert response.upserted_count == len(landed)

    batches = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]
    assert fake.requests <= sum(2 * len(batch) - 1 for batch in batches)


@_PROPERTY_SETTINGS
@given(dims=_dims, batch_size=_batch_sizes, cap=_byte_caps)
def test_index_upsert_against_a_byte_cap(
    property_index: Index, dims: list[int], batch_size: int, cap: int
) -> None:
    get_registry()._reset()
    vectors = _vectors(dims)
    server = _ByteCappedServer(cap)
    with respx.mock:
        respx.post(UPSERT_URL).mock(side_effect=server)
        response = property_index.upsert(
            vectors=vectors, batch_size=batch_size, show_progress=False
        )
    _check_upsert(response, server, vectors, batch_size)


@_PROPERTY_SETTINGS
@given(dims=_dims, batch_size=_batch_sizes, cap=_byte_caps)
def test_async_index_upsert_against_a_byte_cap(
    property_async_index: AsyncIndex,
    property_loop: asyncio.AbstractEventLoop,
    dims: list[int],
    batch_size: int,
    cap: int,
) -> None:
    get_registry()._reset()
    vectors = _vectors(dims)
    server = _ByteCappedServer(cap)

    async def run() -> Any:
        return await property_async_index.upsert(
            vectors=vectors, batch_size=batch_size, show_progress=False
        )

    with respx.mock:
        respx.post(UPSERT_URL).mock(side_effect=server)
        response = property_loop.run_until_complete(run())
    _check_upsert(response, server, vectors, batch_size)


@_PROPERTY_SETTINGS
@given(dims=_dims, batch_size=_batch_sizes, cap=_byte_caps)
def test_grpc_index_upsert_against_a_byte_cap(
    property_grpc_index: GrpcIndex,
    property_channel: _ByteCappedChannel,
    dims: list[int],
    batch_size: int,
    cap: int,
) -> None:
    get_registry()._reset()
    vectors = _vectors(dims)
    property_channel.reset(cap)
    response = property_grpc_index.upsert(
        vectors=vectors, batch_size=batch_size, show_progress=False
    )
    _check_upsert(response, property_channel, vectors, batch_size)
