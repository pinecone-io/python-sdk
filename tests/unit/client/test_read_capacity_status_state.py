"""A response whose ``read_capacity.status`` has no ``state`` still describes and lists.

The 2026-10 spec does not require ``state``. Each case runs sync and async.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient
from pinecone.async_client.indexes import AsyncIndexes
from pinecone.client.indexes import Indexes
from tests.factories import make_index_list_response, make_index_response

BASE_URL = "https://api.test.pinecone.io"

NO_STATE = {"mode": "OnDemand", "status": {"current_shards": None, "current_replicas": None}}


@pytest.fixture
def indexes() -> Indexes:
    return Indexes(
        http=HTTPClient(PineconeConfig(api_key="k", host=BASE_URL), CONTROL_PLANE_API_VERSION)
    )


@pytest.fixture
async def async_indexes() -> AsyncGenerator[AsyncIndexes]:
    http = AsyncHTTPClient(PineconeConfig(api_key="k", host=BASE_URL), CONTROL_PLANE_API_VERSION)
    yield AsyncIndexes(http=http)
    await http.close()


def _mock_describe(read_capacity: dict[str, Any]) -> respx.Route:
    return respx.get(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(200, json=make_index_response(read_capacity=read_capacity))
    )


def _mock_list(read_capacity: dict[str, Any]) -> respx.Route:
    listed = make_index_list_response(
        indexes=[make_index_response(read_capacity=read_capacity), make_index_response(name="b")]
    )
    return respx.get(f"{BASE_URL}/indexes").mock(return_value=httpx.Response(200, json=listed))


@respx.mock
def test_describe_reads_a_status_without_state(indexes: Indexes) -> None:
    _mock_describe(NO_STATE)

    model = indexes.describe("test-index")

    assert model.read_capacity is not None
    assert model.read_capacity.status.state is None


@respx.mock
def test_list_keeps_an_index_whose_status_has_no_state(indexes: Indexes) -> None:
    _mock_list(NO_STATE)

    names = [index.name for index in indexes.list()]

    assert names == ["test-index", "b"]


@respx.mock
async def test_async_describe_reads_a_status_without_state(async_indexes: AsyncIndexes) -> None:
    _mock_describe(NO_STATE)

    model = await async_indexes.describe("test-index")

    assert model.read_capacity is not None
    assert model.read_capacity.status.state is None


@respx.mock
async def test_async_list_keeps_an_index_whose_status_has_no_state(
    async_indexes: AsyncIndexes,
) -> None:
    _mock_list(NO_STATE)

    names = [index.name async for index in async_indexes.list()]

    assert names == ["test-index", "b"]
