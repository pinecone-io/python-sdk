"""NaN and ±inf in a JSON request body are rejected before sending (issue #855).

The JSON encoder writes a non-finite float as ``null``. The server reads that as "no
value", so a NaN metadata field vanished from the stored document while the
upsert reported success. Every JSON body now goes through one check that
raises ``PineconeValueError`` naming the path, and no request is sent.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import PineconeValueError
from pinecone.grpc import GrpcIndex
from pinecone.index import Index

INDEX_HOST = "nan-index-abc123.svc.us-east-1-aws.pinecone.io"
BASE_URL = f"https://{INDEX_HOST}"
NS = "ns"

NON_FINITE = [float("nan"), float("inf"), float("-inf")]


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


@pytest.fixture
def grpc_index() -> GrpcIndex:
    mock_module = MagicMock()
    mock_module.GrpcChannel.return_value = MagicMock()
    with patch.dict("sys.modules", {"pinecone._grpc": mock_module}):
        return GrpcIndex(host=INDEX_HOST, api_key="test-key")


def _mock_all() -> respx.Route:
    return respx.route(host=INDEX_HOST).mock(return_value=httpx.Response(202, json={}))


def _docs(value: float) -> list[dict[str, Any]]:
    return [
        {"_id": "n0", "v": [0.1, 0.2], "rating": 1.0},
        {"_id": "n1", "v": [0.1, 0.2], "rating": value},
    ]


@pytest.mark.parametrize("value", NON_FINITE)
@respx.mock
def test_documents_upsert_rejects_non_finite_field(index: Index, value: float) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        index.documents.upsert(namespace=NS, documents=_docs(value))
    assert excinfo.value.path == "documents[1].rating"
    assert "documents[1].rating" in str(excinfo.value)
    assert not route.called


@pytest.mark.parametrize("value", NON_FINITE)
@respx.mock
async def test_async_documents_upsert_rejects_non_finite_field(
    async_index: AsyncIndex, value: float
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        await async_index.documents.upsert(namespace=NS, documents=_docs(value))
    assert excinfo.value.path == "documents[1].rating"
    assert not route.called


@respx.mock
def test_documents_upsert_rejects_nan_in_vector(index: Index) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        index.documents.upsert(namespace=NS, documents=[{"_id": "n", "v": [math.nan, 0.2]}])
    assert excinfo.value.path == "documents[0].v[0]"
    assert not route.called


@respx.mock
def test_documents_update_rejects_non_finite_set_fields(index: Index) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        index.documents.update(namespace=NS, documents=[{"_id": "n1", "rating": float("-inf")}])
    assert excinfo.value.path == "documents[0].rating"
    assert not route.called


@respx.mock
async def test_async_documents_update_rejects_non_finite_set_fields(
    async_index: AsyncIndex,
) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        await async_index.documents.update(
            namespace=NS, documents=[{"_id": "n1", "rating": float("-inf")}]
        )
    assert excinfo.value.path == "documents[0].rating"
    assert not route.called


@respx.mock
def test_legacy_upsert_rejects_non_finite_metadata(index: Index) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        index.upsert(
            vectors=[{"id": "a", "values": [0.1, 0.2], "metadata": {"score": math.nan}}],
            namespace=NS,
        )
    assert excinfo.value.path is not None
    assert excinfo.value.path.endswith("metadata.score")
    assert not route.called


@respx.mock
def test_upsert_records_rejects_non_finite_field(index: Index) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        index.upsert_records(namespace=NS, records=[{"_id": "r", "price": math.inf}])
    assert excinfo.value.path == "records[0].price"
    assert not route.called


@respx.mock
async def test_async_upsert_records_rejects_non_finite_field(async_index: AsyncIndex) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        await async_index.upsert_records(namespace=NS, records=[{"_id": "r", "price": math.inf}])
    assert excinfo.value.path == "records[0].price"
    assert not route.called


@respx.mock
def test_grpc_upsert_records_rejects_non_finite_field(grpc_index: GrpcIndex) -> None:
    route = _mock_all()
    with pytest.raises(PineconeValueError) as excinfo:
        grpc_index.upsert_records(namespace=NS, records=[{"_id": "r", "price": math.nan}])
    assert excinfo.value.path == "records[0].price"
    assert not route.called


@respx.mock
def test_none_values_still_send(index: Index) -> None:
    route = _mock_all()
    index.documents.update(namespace=NS, documents=[{"_id": "n1", "rating": 2.5, "note": None}])
    assert route.called
