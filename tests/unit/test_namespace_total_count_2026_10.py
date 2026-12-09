"""An omitted ``total_count`` reads as ``None``, not ``0``.

2026-10 makes ``total_count`` optional on ``ListNamespacesResponse`` (REST and
gRPC), so "not reported" must stay distinguishable from "no namespaces".
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from pinecone import AsyncIndex, Index
from pinecone.grpc import GrpcIndex

INDEX_HOST = "ns-total-count-abc123.svc.pinecone.io"
NS_URL = f"https://{INDEX_HOST}/namespaces"
NAMESPACES = [{"name": "ns1", "record_count": "3"}]


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=INDEX_HOST, api_key="test-key")
    yield client
    await client.close()


def _grpc_index(reply: dict[str, Any]) -> GrpcIndex:
    channel = MagicMock()
    channel.list_namespaces.return_value = reply
    module = MagicMock()
    module.GrpcChannel.return_value = channel
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        return GrpcIndex(host=INDEX_HOST, api_key="test-key")


@respx.mock
def test_rest_omitted_total_count_is_none() -> None:
    respx.get(NS_URL).mock(return_value=httpx.Response(200, json={"namespaces": NAMESPACES}))

    result = Index(host=INDEX_HOST, api_key="test-key").list_namespaces_paginated()

    assert result.total_count is None
    assert [ns.name for ns in result] == ["ns1"]


@respx.mock
def test_rest_reported_zero_stays_zero() -> None:
    respx.get(NS_URL).mock(
        return_value=httpx.Response(200, json={"namespaces": [], "total_count": 0})
    )

    assert Index(host=INDEX_HOST, api_key="test-key").list_namespaces_paginated().total_count == 0


@respx.mock
async def test_async_rest_omitted_total_count_is_none(async_index: AsyncIndex) -> None:
    respx.get(NS_URL).mock(return_value=httpx.Response(200, json={"namespaces": NAMESPACES}))

    result = await async_index.list_namespaces_paginated()

    assert result.total_count is None


@respx.mock
async def test_async_rest_reported_zero_stays_zero(async_index: AsyncIndex) -> None:
    respx.get(NS_URL).mock(
        return_value=httpx.Response(200, json={"namespaces": [], "total_count": 0})
    )

    assert (await async_index.list_namespaces_paginated()).total_count == 0


def test_grpc_omitted_total_count_is_none() -> None:
    index = _grpc_index({"namespaces": [{"name": "ns1", "record_count": 3}]})

    result = index.list_namespaces_paginated()

    assert result.total_count is None
    assert [ns.name for ns in result] == ["ns1"]


def test_grpc_reported_zero_stays_zero() -> None:
    index = _grpc_index({"namespaces": [], "total_count": 0})

    assert index.list_namespaces_paginated().total_count == 0
