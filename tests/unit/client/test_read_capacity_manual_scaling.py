"""A ``manual`` read-capacity block without ``scaling`` is sent with ``"scaling": "Manual"``.

2026-10 rejects a scaling block sent without ``scaling``. Each case runs sync and async.
"""

from __future__ import annotations

import warnings
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import orjson
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient
from pinecone.async_client.indexes import AsyncIndexes
from pinecone.client.indexes import Indexes
from tests.factories import make_index_response

BASE_URL = "https://api.test.pinecone.io"
SCHEMA = {"fields": {"embedding": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}}

MANUAL_WITHOUT_SCALING = {"mode": "Dedicated", "dedicated": {"manual": {"replicas": 2}}}
LEGACY_MANUAL_WITHOUT_SCALING = {
    "mode": "Dedicated",
    "dedicated": {"node_type": "b1", "manual": {"shards": 1, "replicas": 2}},
}
CREATE_MANUAL_WITHOUT_SCALING = {
    "mode": "Dedicated",
    "dedicated": {"node_type": "b1", "shards": 1, "manual": {"replicas": 1}},
}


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


def _body(route: respx.Route) -> dict[str, Any]:
    body: dict[str, Any] = orjson.loads(route.calls.last.request.content)
    return body


def _mock_configure() -> respx.Route:
    return respx.patch(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(200, json=make_index_response())
    )


def _mock_create() -> respx.Route:
    return respx.post(f"{BASE_URL}/indexes").mock(
        return_value=httpx.Response(201, json=make_index_response())
    )


@respx.mock
def test_configure_adds_manual_scaling_to_a_manual_block(indexes: Indexes) -> None:
    route = _mock_configure()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        indexes.configure("test-index", read_capacity=MANUAL_WITHOUT_SCALING)

    assert _body(route)["read_capacity"] == {
        "mode": "Dedicated",
        "dedicated": {"manual": {"replicas": 2}, "scaling": "Manual"},
    }


@respx.mock
def test_configure_adds_manual_scaling_to_a_legacy_manual_block(indexes: Indexes) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match="sent it as"):
        indexes.configure("test-index", read_capacity=LEGACY_MANUAL_WITHOUT_SCALING)

    assert _body(route)["read_capacity"]["dedicated"] == {
        "node_type": "b1",
        "shards": 1,
        "scaling": "Manual",
        "manual": {"replicas": 2},
    }


@respx.mock
def test_create_adds_manual_scaling_to_a_manual_block(indexes: Indexes) -> None:
    route = _mock_create()

    indexes.create(
        name="test-index", schema=SCHEMA, read_capacity=CREATE_MANUAL_WITHOUT_SCALING, timeout=-1
    )

    assert _body(route)["read_capacity"]["dedicated"]["scaling"] == "Manual"


@respx.mock
def test_scaling_is_not_guessed_when_an_auto_block_is_also_sent(indexes: Indexes) -> None:
    route = _mock_configure()
    both_blocks = {
        "mode": "Dedicated",
        "dedicated": {
            "manual": {"replicas": 2},
            "auto": {"min_replicas": 1, "max_replicas": 3},
        },
    }

    indexes.configure("test-index", read_capacity=both_blocks)

    assert _body(route)["read_capacity"] == both_blocks


@respx.mock
def test_an_explicit_scaling_is_left_alone(indexes: Indexes) -> None:
    route = _mock_configure()
    auto = {
        "mode": "Dedicated",
        "dedicated": {"scaling": "Auto", "manual": {"replicas": 2}},
    }

    indexes.configure("test-index", read_capacity=auto)

    assert _body(route)["read_capacity"] == auto


@respx.mock
def test_the_caller_dict_is_not_mutated(indexes: Indexes) -> None:
    _mock_configure()
    read_capacity = {"mode": "Dedicated", "dedicated": {"manual": {"replicas": 2}}}

    indexes.configure("test-index", read_capacity=read_capacity)

    assert read_capacity == MANUAL_WITHOUT_SCALING


@respx.mock
async def test_async_configure_adds_manual_scaling_to_a_manual_block(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_configure()

    await async_indexes.configure("test-index", read_capacity=MANUAL_WITHOUT_SCALING)

    assert _body(route)["read_capacity"]["dedicated"] == {
        "manual": {"replicas": 2},
        "scaling": "Manual",
    }


@respx.mock
async def test_async_create_adds_manual_scaling_to_a_manual_block(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create()

    await async_indexes.create(
        name="test-index", schema=SCHEMA, read_capacity=CREATE_MANUAL_WITHOUT_SCALING, timeout=-1
    )

    assert _body(route)["read_capacity"]["dedicated"]["scaling"] == "Manual"
