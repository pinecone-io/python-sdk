"""Which ``None`` values reach the wire in vector metadata.

An argument the caller leaves unset (``metadata``, ``sparse_values``,
``set_metadata``, a missing DataFrame cell) is never sent, on REST or gRPC. A
``None`` the caller writes as a metadata value is sent as written, as a JSON
``null`` over REST and a ``NullValue`` over gRPC, and the server rejects it
with a 400 on both. The Rust tests in ``rust/src/transport.rs`` cover the
``NullValue`` encoding.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import orjson
import pytest
import respx

from pinecone.async_client.async_index import AsyncIndex
from pinecone.grpc import GrpcIndex
from pinecone.index import Index
from pinecone.models.vectors.vector import Vector

HOST = "none-md-idx.svc.us-east-1-aws.pinecone.io"
UPSERT_URL = f"https://{HOST}/vectors/upsert"
UPDATE_URL = f"https://{HOST}/vectors/update"

UNSET_METADATA_INPUTS: list[Any] = [
    ("v-1", [0.1, 0.2]),
    {"id": "v-1", "values": [0.1, 0.2]},
    {"id": "v-1", "values": [0.1, 0.2], "metadata": None},
    Vector(id="v-1", values=[0.1, 0.2]),
]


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


@pytest.fixture
def channel() -> MagicMock:
    ch = MagicMock()
    ch.upsert.return_value = {"upserted_count": 1}
    ch.update.return_value = {}
    return ch


@pytest.fixture
def grpc_index(channel: MagicMock) -> GrpcIndex:
    module = MagicMock()
    module.GrpcChannel.return_value = channel
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        return GrpcIndex(host=HOST, api_key="test-key")


def _sent(route: respx.Route) -> dict[str, Any]:
    body: dict[str, Any] = orjson.loads(route.calls.last.request.content)
    return body


def _upsert_route() -> respx.Route:
    return respx.post(UPSERT_URL).mock(return_value=httpx.Response(200, json={"upsertedCount": 1}))


def _update_route() -> respx.Route:
    return respx.post(UPDATE_URL).mock(return_value=httpx.Response(200, json={}))


def _grpc_vectors(channel: MagicMock) -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = channel.upsert.call_args[0][0]
    return vectors


class TestUnsetArgumentsAreNotSent:
    @pytest.mark.parametrize("vector", UNSET_METADATA_INPUTS)
    @respx.mock
    def test_rest_upsert(self, index: Index, vector: Any) -> None:
        route = _upsert_route()
        index.upsert(vectors=[vector], namespace="ns")
        assert _sent(route)["vectors"] == [{"id": "v-1", "values": [0.1, 0.2]}]

    @pytest.mark.parametrize("vector", UNSET_METADATA_INPUTS)
    @respx.mock
    async def test_async_rest_upsert(self, async_index: AsyncIndex, vector: Any) -> None:
        route = _upsert_route()
        await async_index.upsert(vectors=[vector], namespace="ns")
        assert _sent(route)["vectors"] == [{"id": "v-1", "values": [0.1, 0.2]}]

    @pytest.mark.parametrize("vector", UNSET_METADATA_INPUTS)
    def test_grpc_upsert(self, grpc_index: GrpcIndex, channel: MagicMock, vector: Any) -> None:
        grpc_index.upsert(vectors=[vector], namespace="ns")
        assert _grpc_vectors(channel) == [{"id": "v-1", "values": [0.1, 0.2]}]

    @respx.mock
    def test_rest_upsert_from_dataframe_missing_metadata_cell(self, index: Index) -> None:
        pd = pytest.importorskip("pandas")
        route = _upsert_route()
        df = pd.DataFrame(
            [
                {"id": "v-1", "values": [0.1, 0.2], "metadata": {"genre": "drama"}},
                {"id": "v-2", "values": [0.3, 0.4]},
            ]
        )
        index.upsert_from_dataframe(df, namespace="ns", show_progress=False)
        assert _sent(route)["vectors"][1] == {"id": "v-2", "values": [0.3, 0.4]}

    def test_grpc_upsert_from_dataframe_missing_metadata_cell(
        self, grpc_index: GrpcIndex, channel: MagicMock
    ) -> None:
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame(
            [
                {"id": "v-1", "values": [0.1, 0.2], "metadata": {"genre": "drama"}},
                {"id": "v-2", "values": [0.3, 0.4]},
            ]
        )
        grpc_index.upsert_from_dataframe(df, namespace="ns", show_progress=False)
        assert "metadata" not in _grpc_vectors(channel)[1]

    @respx.mock
    def test_rest_update(self, index: Index) -> None:
        route = _update_route()
        index.update(id="v-1", values=[0.1, 0.2], namespace="ns")
        assert "setMetadata" not in _sent(route)

    @respx.mock
    async def test_async_rest_update(self, async_index: AsyncIndex) -> None:
        route = _update_route()
        await async_index.update(id="v-1", values=[0.1, 0.2], namespace="ns")
        assert "setMetadata" not in _sent(route)

    def test_grpc_update(self, grpc_index: GrpcIndex, channel: MagicMock) -> None:
        grpc_index.update(id="v-1", values=[0.1, 0.2], namespace="ns")
        assert channel.update.call_args.kwargs["set_metadata"] is None


class TestNoneTheCallerWroteIsSent:
    @respx.mock
    def test_rest_upsert(self, index: Index) -> None:
        route = _upsert_route()
        index.upsert(vectors=[("v-1", [0.1, 0.2], {"tag": None})], namespace="ns")
        assert _sent(route)["vectors"][0]["metadata"] == {"tag": None}

    @respx.mock
    async def test_async_rest_upsert(self, async_index: AsyncIndex) -> None:
        route = _upsert_route()
        await async_index.upsert(vectors=[("v-1", [0.1, 0.2], {"tag": None})], namespace="ns")
        assert _sent(route)["vectors"][0]["metadata"] == {"tag": None}

    def test_grpc_upsert(self, grpc_index: GrpcIndex, channel: MagicMock) -> None:
        grpc_index.upsert(vectors=[("v-1", [0.1, 0.2], {"tag": None})], namespace="ns")
        assert _grpc_vectors(channel)[0]["metadata"] == {"tag": None}

    @respx.mock
    def test_rest_update(self, index: Index) -> None:
        route = _update_route()
        index.update(id="v-1", set_metadata={"tag": None}, namespace="ns")
        assert _sent(route)["setMetadata"] == {"tag": None}

    @respx.mock
    async def test_async_rest_update(self, async_index: AsyncIndex) -> None:
        route = _update_route()
        await async_index.update(id="v-1", set_metadata={"tag": None}, namespace="ns")
        assert _sent(route)["setMetadata"] == {"tag": None}

    def test_grpc_update(self, grpc_index: GrpcIndex, channel: MagicMock) -> None:
        grpc_index.update(id="v-1", set_metadata={"tag": None}, namespace="ns")
        assert channel.update.call_args.kwargs["set_metadata"] == {"tag": None}
