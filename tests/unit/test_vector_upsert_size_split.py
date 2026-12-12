"""Batched vector upserts against the server's request-size cap.

The vector upsert route rejects an oversize request with 400 INVALID_ARGUMENT
"Request size 3MB exceeds the maximum supported size of 2MB", not 413, over
REST and gRPC alike. At 1536 dimensions a 500-vector batch can go over that
cap, especially with metadata, so a batched upsert must halve the rejected
batch and resend it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import orjson
import pytest
import respx

from pinecone._internal.bulk import get_registry
from pinecone._internal.bulk.split import _is_payload_too_large
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import ApiError
from pinecone.grpc import GrpcIndex
from pinecone.index import Index

HOST = "vector-cap-idx.svc.us-east-1-aws.pinecone.io"
UPSERT_URL = f"https://{HOST}/vectors/upsert"
MAX_VECTORS = 40
SIZE_MESSAGE = (
    "Request size 3MB exceeds the maximum supported size of 2MB. "
    "Split the upsert into smaller batches."
)


@pytest.fixture(autouse=True)
def _fresh_registry() -> Iterator[None]:
    get_registry()._reset()
    yield
    get_registry()._reset()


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


def _vectors(n: int) -> list[dict[str, Any]]:
    return [{"id": f"v-{i}", "values": [0.1, 0.2]} for i in range(n)]


class _CappedServer:
    """Answers a request over ``MAX_VECTORS`` vectors the way the gateway does."""

    def __init__(self) -> None:
        self.received: list[str] = []
        self.rejected = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        vectors = orjson.loads(request.content)["vectors"]
        if len(vectors) > MAX_VECTORS:
            self.rejected += 1
            return httpx.Response(400, json={"code": 3, "message": SIZE_MESSAGE, "details": []})
        self.received.extend(v["id"] for v in vectors)
        return httpx.Response(200, json={"upsertedCount": len(vectors)})


class _CappedChannel:
    """A gRPC channel whose upsert raises what the transport raises for the cap."""

    def __init__(self) -> None:
        self.received: list[str] = []

    def upsert(self, vectors: list[dict[str, Any]], namespace: Any, **_: Any) -> dict[str, Any]:
        if len(vectors) > MAX_VECTORS:
            raise ApiError(SIZE_MESSAGE, status_code=400, code="INVALID_ARGUMENT")
        self.received.extend(v["id"] for v in vectors)
        return {"upserted_count": len(vectors)}


def _grpc_index(channel: Any) -> GrpcIndex:
    module = MagicMock()
    module.GrpcChannel.return_value = channel
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        return GrpcIndex(host=HOST, api_key="test-key")


@pytest.mark.parametrize(
    ("status", "message", "splits"),
    [
        (400, SIZE_MESSAGE, True),
        (400, "Total upsert request size exceeds the maximum limit of 2 megabytes.", True),
        (413, "Payload Too Large", True),
        (400, "Sparse vector size 3000 exceeds the maximum size of 2048", False),
        (400, "Vector dimension 2 does not match the dimension of the index 3", False),
    ],
)
def test_only_size_rejections_split(status: int, message: str, splits: bool) -> None:
    exc = ApiError(message, status_code=status)
    assert _is_payload_too_large(exc, [{}, {}]) is splits
    assert _is_payload_too_large(exc, [{}]) is False


@respx.mock
def test_rest_batched_upsert_halves_a_batch_over_the_size_cap(index: Index) -> None:
    server = _CappedServer()
    respx.post(UPSERT_URL).mock(side_effect=server)

    response = index.upsert(vectors=_vectors(100), batch_size=100, show_progress=False)

    assert server.rejected > 0
    assert sorted(server.received) == sorted(v["id"] for v in _vectors(100))
    assert response.upserted_count == 100
    assert not response.has_errors


@respx.mock
async def test_async_batched_upsert_halves_a_batch_over_the_size_cap(
    async_index: AsyncIndex,
) -> None:
    server = _CappedServer()
    respx.post(UPSERT_URL).mock(side_effect=server)

    response = await async_index.upsert(vectors=_vectors(100), batch_size=100, show_progress=False)

    assert server.rejected > 0
    assert response.upserted_count == 100
    assert not response.has_errors


def test_grpc_batched_upsert_halves_a_batch_over_the_size_cap() -> None:
    channel = _CappedChannel()
    index = _grpc_index(channel)

    response = index.upsert(vectors=_vectors(100), batch_size=100, show_progress=False)

    assert sorted(channel.received) == sorted(v["id"] for v in _vectors(100))
    assert response.upserted_count == 100
    assert not response.has_errors


def test_grpc_upsert_from_dataframe_halves_a_batch_over_the_size_cap() -> None:
    pd = pytest.importorskip("pandas")
    channel = _CappedChannel()
    index = _grpc_index(channel)

    response = index.upsert_from_dataframe(
        pd.DataFrame(_vectors(100)), batch_size=100, show_progress=False
    )

    assert response.upserted_count == 100
    assert not response.has_errors


@respx.mock
def test_rest_upsert_from_dataframe_recovers_with_its_default_batch(index: Index) -> None:
    pd = pytest.importorskip("pandas")
    server = _CappedServer()
    respx.post(UPSERT_URL).mock(side_effect=server)

    response = index.upsert_from_dataframe(pd.DataFrame(_vectors(250)), show_progress=False)

    assert response.upserted_count == 250
    assert not response.has_errors
