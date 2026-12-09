"""The shard count moved from ``dedicated.manual.shards`` to ``dedicated.shards`` in 2026-10.

The 2026-07 request shape keeps working on create, create_for_model and
configure, sync and async: it is sent in the 2026-10 shape with a
DeprecationWarning, and ``dedicated.shards`` wins when both are given.
"""

from __future__ import annotations

import re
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
SHARDS_MOVED = r"\['dedicated'\]\['shards'\]"
SCHEMA = {"fields": {"embedding": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}}

NEW_SHAPE: dict[str, Any] = {
    "mode": "Dedicated",
    "dedicated": {
        "node_type": "t1",
        "shards": 2,
        "scaling": "Manual",
        "manual": {"replicas": 3},
    },
}
LEGACY_SHAPE: dict[str, Any] = {
    "mode": "Dedicated",
    "dedicated": {
        "node_type": "t1",
        "scaling": "Manual",
        "manual": {"shards": 2, "replicas": 3},
    },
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


def _mock_create() -> respx.Route:
    return respx.post(f"{BASE_URL}/indexes").mock(
        return_value=httpx.Response(201, json=make_index_response())
    )


def _mock_create_for_model() -> respx.Route:
    return respx.post(f"{BASE_URL}/indexes/create-for-model").mock(
        return_value=httpx.Response(201, json=make_index_response())
    )


def _mock_configure() -> respx.Route:
    return respx.patch(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(200, json=make_index_response())
    )


def _create(indexes: Indexes, read_capacity: dict[str, Any]) -> None:
    indexes.create(name="test-index", schema=SCHEMA, read_capacity=read_capacity, timeout=-1)


@respx.mock
def test_create_sends_the_legacy_shape_as_the_2026_10_shape(indexes: Indexes) -> None:
    route = _mock_create()
    _create(indexes, NEW_SHAPE)
    new_body = _body(route)

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        _create(indexes, LEGACY_SHAPE)

    assert _body(route) == new_body
    assert new_body["read_capacity"] == NEW_SHAPE


@respx.mock
def test_the_deprecation_warning_points_at_the_caller_once(indexes: Indexes) -> None:
    _mock_create()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        indexes.create(name="test-index", schema=SCHEMA, read_capacity=LEGACY_SHAPE, timeout=-1)

    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert deprecations[0].filename == __file__


@respx.mock
def test_the_new_shape_emits_no_warning(indexes: Indexes) -> None:
    _mock_create()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _create(indexes, NEW_SHAPE)


@respx.mock
def test_dedicated_shards_wins_over_legacy_manual_shards(indexes: Indexes) -> None:
    route = _mock_create()
    both = {
        "mode": "Dedicated",
        "dedicated": {
            "node_type": "t1",
            "shards": 4,
            "scaling": "Manual",
            "manual": {"shards": 2, "replicas": 3},
        },
    }

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        _create(indexes, both)

    assert _body(route)["read_capacity"]["dedicated"] == {
        "node_type": "t1",
        "shards": 4,
        "scaling": "Manual",
        "manual": {"replicas": 3},
    }


@respx.mock
def test_the_callers_dict_is_not_mutated(indexes: Indexes) -> None:
    _mock_create()
    legacy = {
        "mode": "Dedicated",
        "dedicated": {
            "node_type": "t1",
            "scaling": "Manual",
            "manual": {"shards": 2, "replicas": 3},
        },
    }

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        _create(indexes, legacy)

    assert legacy["dedicated"] == {
        "node_type": "t1",
        "scaling": "Manual",
        "manual": {"shards": 2, "replicas": 3},
    }


@respx.mock
def test_create_with_a_legacy_spec_sends_the_2026_10_shape(indexes: Indexes) -> None:
    from pinecone.models.indexes.specs import ServerlessSpec

    route = _mock_create()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.create(
            name="test-index",
            spec=ServerlessSpec(cloud="aws", region="us-east-1", read_capacity=LEGACY_SHAPE),
            dimension=4,
            timeout=-1,
        )

    assert _body(route)["read_capacity"] == NEW_SHAPE


@respx.mock
def test_create_for_model_sends_the_legacy_shape_as_the_2026_10_shape(indexes: Indexes) -> None:
    route = _mock_create_for_model()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.create_for_model(
            name="test-index",
            cloud="aws",
            region="us-east-1",
            embed={"model": "multilingual-e5-large", "field_map": {"text": "chunk_text"}},
            read_capacity=LEGACY_SHAPE,
            timeout=-1,
        )

    assert _body(route)["read_capacity"] == NEW_SHAPE


@respx.mock
def test_configure_sends_the_legacy_shape_as_the_2026_10_shape(indexes: Indexes) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.configure("test-index", read_capacity=LEGACY_SHAPE)

    assert _body(route)["read_capacity"] == NEW_SHAPE


@respx.mock
def test_configure_a_shards_only_manual_block_changes_only_the_shard_count(
    indexes: Indexes,
) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.configure(
            "test-index",
            read_capacity={
                "mode": "Dedicated",
                "dedicated": {"scaling": "Manual", "manual": {"shards": 3}},
            },
        )

    assert _body(route)["read_capacity"] == {"mode": "Dedicated", "dedicated": {"shards": 3}}


@respx.mock
def test_configure_deprecated_serverless_read_capacity_also_moves_shards(
    indexes: Indexes,
) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.configure("test-index", serverless_read_capacity=LEGACY_SHAPE)

    assert _body(route)["read_capacity"] == NEW_SHAPE


@respx.mock
async def test_async_create_sends_the_legacy_shape_as_the_2026_10_shape(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create()
    await async_indexes.create(
        name="test-index", schema=SCHEMA, read_capacity=NEW_SHAPE, timeout=-1
    )
    new_body = _body(route)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await async_indexes.create(
            name="test-index", schema=SCHEMA, read_capacity=LEGACY_SHAPE, timeout=-1
        )

    assert _body(route) == new_body
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert deprecations[0].filename == __file__


@respx.mock
async def test_async_create_for_model_sends_the_legacy_shape_as_the_2026_10_shape(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create_for_model()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        await async_indexes.create_for_model(
            name="test-index",
            cloud="aws",
            region="us-east-1",
            embed={"model": "multilingual-e5-large", "field_map": {"text": "chunk_text"}},
            read_capacity=LEGACY_SHAPE,
            timeout=-1,
        )

    assert _body(route)["read_capacity"] == NEW_SHAPE


@respx.mock
async def test_async_configure_sends_the_legacy_shape_as_the_2026_10_shape(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        await async_indexes.configure("test-index", read_capacity=LEGACY_SHAPE)

    assert _body(route)["read_capacity"] == NEW_SHAPE


@respx.mock
async def test_async_dedicated_shards_wins_over_legacy_manual_shards(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        await async_indexes.configure(
            "test-index",
            read_capacity={
                "mode": "Dedicated",
                "dedicated": {
                    "shards": 5,
                    "scaling": "Manual",
                    "manual": {"shards": 2, "replicas": 1},
                },
            },
        )

    assert _body(route)["read_capacity"] == {
        "mode": "Dedicated",
        "dedicated": {"shards": 5, "scaling": "Manual", "manual": {"replicas": 1}},
    }


BOTH_SHAPES: dict[str, Any] = {
    "mode": "Dedicated",
    "dedicated": {
        "node_type": "t1",
        "shards": 4,
        "scaling": "Manual",
        "manual": {"shards": 2, "replicas": 3},
    },
}
SENT_LEGACY = r"sent it as read_capacity\['dedicated'\]\['shards'\]=2\."
KEPT_NEW = (
    r"read_capacity\['dedicated'\]\['shards'\]=4 was also given and wins, "
    r"so manual\['shards'\]=2 was not sent\."
)


def _deprecation_messages(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]


@respx.mock
def test_the_warning_names_the_shard_count_it_sent(indexes: Indexes) -> None:
    _mock_create()

    with pytest.warns(DeprecationWarning, match=SENT_LEGACY):
        _create(indexes, LEGACY_SHAPE)


@respx.mock
def test_the_warning_says_the_legacy_count_lost_when_both_are_given(indexes: Indexes) -> None:
    route = _mock_configure()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        indexes.configure("test-index", read_capacity=BOTH_SHAPES)

    (message,) = _deprecation_messages(caught)
    assert re.search(KEPT_NEW, message)
    assert "sent it as" not in message
    assert _body(route)["read_capacity"]["dedicated"]["shards"] == 4


@respx.mock
async def test_async_the_warning_names_the_shard_count_it_sent(
    async_indexes: AsyncIndexes,
) -> None:
    _mock_configure()

    with pytest.warns(DeprecationWarning, match=SENT_LEGACY):
        await async_indexes.configure("test-index", read_capacity=LEGACY_SHAPE)


@respx.mock
async def test_async_the_warning_says_the_legacy_count_lost_when_both_are_given(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await async_indexes.create(
            name="test-index", schema=SCHEMA, read_capacity=BOTH_SHAPES, timeout=-1
        )

    (message,) = _deprecation_messages(caught)
    assert re.search(KEPT_NEW, message)
    assert "sent it as" not in message
    assert _body(route)["read_capacity"]["dedicated"]["shards"] == 4


SHARDS_ONLY_MANUAL: dict[str, Any] = {
    "mode": "Dedicated",
    "dedicated": {"node_type": "t1", "scaling": "Manual", "manual": {"shards": 2}},
}
CREATE_WITHOUT_REPLICAS = {
    "mode": "Dedicated",
    "dedicated": {"node_type": "t1", "shards": 2, "scaling": "Manual", "manual": {}},
}


@respx.mock
def test_create_without_replicas_keeps_the_block_for_the_server_to_reject(
    indexes: Indexes,
) -> None:
    route = _mock_create()

    with pytest.warns(DeprecationWarning, match=SENT_LEGACY):
        _create(indexes, SHARDS_ONLY_MANUAL)

    assert _body(route)["read_capacity"] == CREATE_WITHOUT_REPLICAS


@respx.mock
def test_create_for_model_without_replicas_keeps_the_block(indexes: Indexes) -> None:
    route = _mock_create_for_model()

    with pytest.warns(DeprecationWarning, match=SENT_LEGACY):
        indexes.create_for_model(
            name="test-index",
            cloud="aws",
            region="us-east-1",
            embed={"model": "multilingual-e5-large", "field_map": {"text": "chunk_text"}},
            read_capacity=SHARDS_ONLY_MANUAL,
            timeout=-1,
        )

    assert _body(route)["read_capacity"] == CREATE_WITHOUT_REPLICAS


@respx.mock
async def test_async_create_without_replicas_keeps_the_block(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create()

    with pytest.warns(DeprecationWarning, match=SENT_LEGACY):
        await async_indexes.create(
            name="test-index", schema=SCHEMA, read_capacity=SHARDS_ONLY_MANUAL, timeout=-1
        )

    assert _body(route)["read_capacity"] == CREATE_WITHOUT_REPLICAS


@respx.mock
async def test_async_configure_shards_only_sends_only_the_shard_count(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match=SENT_LEGACY):
        await async_indexes.configure("test-index", read_capacity=SHARDS_ONLY_MANUAL)

    assert _body(route)["read_capacity"] == {
        "mode": "Dedicated",
        "dedicated": {"node_type": "t1", "shards": 2},
    }
