"""Dedicated read capacity with replica autoscaling (``scaling: "Auto"``), API 2026-10.

The request side is a dict sent as given, typed by ``ReadCapacityParams``; the
response side decodes ``dedicated.auto`` into ``ScalingConfigAuto``. Covers
create, create_for_model, configure and create_index_from_backup, sync and
async, plus the one SDK-side translation that touches ``auto``: a 2026-07
``manual.shards`` sent beside ``scaling: "Auto"``.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
import respx

from pinecone import (
    AsyncPinecone,
    Pinecone,
    ReadCapacityAutoScaling,
    ReadCapacityDedicatedParams,
    ReadCapacityManualScaling,
    ReadCapacityParams,
    ScalingConfigAuto,
)
from pinecone._internal.adapters.indexes_adapter import IndexesAdapter
from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient
from pinecone.async_client.indexes import AsyncIndexes
from pinecone.client.indexes import Indexes
from pinecone.errors.exceptions import ForbiddenError
from pinecone.models.indexes.read_capacity import ReadCapacityDedicatedResponse
from tests.factories import make_index_response
from tests.unit.json_reference import reference_dumps

BASE_URL = "https://api.test.pinecone.io"
SHARDS_MOVED = r"\['dedicated'\]\['shards'\]"
SCHEMA = {"fields": {"embedding": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}}
EMBED = {"model": "multilingual-e5-large", "field_map": {"text": "chunk_text"}}

AUTO: ReadCapacityParams = {
    "mode": "Dedicated",
    "dedicated": {
        "node_type": "b1",
        "shards": 2,
        "scaling": "Auto",
        "auto": {"min_replicas": 1, "max_replicas": 3},
    },
}
AUTO_PATCH: ReadCapacityParams = {
    "mode": "Dedicated",
    "dedicated": {"scaling": "Auto", "auto": {"min_replicas": 2, "max_replicas": 5}},
}
AUTO_DESCRIBED: dict[str, Any] = {
    "mode": "Dedicated",
    "dedicated": {
        "node_type": "b1",
        "shards": 2,
        "scaling": "Auto",
        "auto": {"min_replicas": 1, "max_replicas": 3},
    },
    "status": {"state": "Ready", "current_shards": 2, "current_replicas": 2},
}
LEGACY_SHARDS_WITH_AUTO: dict[str, Any] = {
    "mode": "Dedicated",
    "dedicated": {
        "node_type": "b1",
        "scaling": "Auto",
        "manual": {"shards": 2},
        "auto": {"min_replicas": 1, "max_replicas": 3},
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
    body: dict[str, Any] = json.loads(route.calls.last.request.content)
    return body


def _index(read_capacity: dict[str, Any] = AUTO_DESCRIBED) -> dict[str, Any]:
    return make_index_response(read_capacity=read_capacity)


def _mock_create() -> respx.Route:
    return respx.post(f"{BASE_URL}/indexes").mock(return_value=httpx.Response(201, json=_index()))


def _mock_create_for_model() -> respx.Route:
    return respx.post(f"{BASE_URL}/indexes/create-for-model").mock(
        return_value=httpx.Response(201, json=_index())
    )


def _mock_configure() -> respx.Route:
    return respx.patch(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(200, json=_index())
    )


def _mock_restore() -> respx.Route:
    return respx.post(f"{BASE_URL}/backups/bk-1/create-index").mock(
        return_value=httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "ix-1"})
    )


def _assert_auto(read_capacity: object, minimum: int = 1, maximum: int = 3) -> None:
    assert isinstance(read_capacity, ReadCapacityDedicatedResponse)
    dedicated = read_capacity.dedicated
    assert dedicated.scaling == "Auto"
    assert dedicated.manual is None
    assert dedicated.auto == ScalingConfigAuto(min_replicas=minimum, max_replicas=maximum)


@respx.mock
def test_create_sends_auto_scaling_as_given_and_decodes_it(indexes: Indexes) -> None:
    route = _mock_create()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = indexes.create(name="test-index", schema=SCHEMA, read_capacity=AUTO, timeout=-1)

    assert _body(route)["read_capacity"] == AUTO
    _assert_auto(model.read_capacity)


@respx.mock
def test_create_for_model_sends_auto_scaling_as_given(indexes: Indexes) -> None:
    route = _mock_create_for_model()

    model = indexes.create_for_model(
        name="test-index",
        cloud="aws",
        region="us-east-1",
        embed=EMBED,
        read_capacity=AUTO,
        timeout=-1,
    )

    assert _body(route)["read_capacity"] == AUTO
    _assert_auto(model.read_capacity)


@respx.mock
def test_configure_sends_only_the_auto_bounds(indexes: Indexes) -> None:
    route = _mock_configure()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = indexes.configure("test-index", read_capacity=AUTO_PATCH)

    assert _body(route) == {"read_capacity": AUTO_PATCH}
    _assert_auto(model.read_capacity)


@respx.mock
def test_configure_back_to_manual_sends_the_manual_block(indexes: Indexes) -> None:
    route = _mock_configure()
    manual: ReadCapacityParams = {
        "mode": "Dedicated",
        "dedicated": {"scaling": "Manual", "manual": {"replicas": 0}},
    }

    indexes.configure("test-index", read_capacity=manual)

    assert _body(route)["read_capacity"] == manual


@respx.mock
def test_create_index_from_backup_sends_auto_scaling_as_given() -> None:
    route = _mock_restore()
    pc = Pinecone(api_key="k", host=BASE_URL)

    pc.create_index_from_backup(name="test-index", backup_id="bk-1", read_capacity=AUTO, timeout=-1)

    assert _body(route)["read_capacity"] == AUTO


@respx.mock
def test_configure_index_shim_sends_auto_scaling_as_given() -> None:
    route = _mock_configure()
    pc = Pinecone(api_key="k", host=BASE_URL)

    pc.configure_index("test-index", read_capacity=AUTO_PATCH)

    assert _body(route) == {"read_capacity": AUTO_PATCH}


@respx.mock
def test_a_403_for_an_organization_without_autoscaling_raises_forbidden(
    indexes: Indexes,
) -> None:
    respx.patch(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(
            403,
            json={
                "error": {
                    "code": "FORBIDDEN",
                    "message": "Replica autoscaling is not enabled for this organization.",
                },
                "status": 403,
            },
        )
    )

    with pytest.raises(ForbiddenError) as excinfo:
        indexes.configure("test-index", read_capacity=AUTO_PATCH)

    assert excinfo.value.status_code == 403


@respx.mock
async def test_async_create_sends_auto_scaling_as_given_and_decodes_it(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create()

    model = await async_indexes.create(
        name="test-index", schema=SCHEMA, read_capacity=AUTO, timeout=-1
    )

    assert _body(route)["read_capacity"] == AUTO
    _assert_auto(model.read_capacity)


@respx.mock
async def test_async_create_for_model_sends_auto_scaling_as_given(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create_for_model()

    await async_indexes.create_for_model(
        name="test-index",
        cloud="aws",
        region="us-east-1",
        embed=EMBED,
        read_capacity=AUTO,
        timeout=-1,
    )

    assert _body(route)["read_capacity"] == AUTO


@respx.mock
async def test_async_configure_sends_only_the_auto_bounds(async_indexes: AsyncIndexes) -> None:
    route = _mock_configure()

    model = await async_indexes.configure("test-index", read_capacity=AUTO_PATCH)

    assert _body(route) == {"read_capacity": AUTO_PATCH}
    _assert_auto(model.read_capacity)


@respx.mock
async def test_async_create_index_from_backup_sends_auto_scaling_as_given() -> None:
    route = _mock_restore()
    async with AsyncPinecone(api_key="k", host=BASE_URL) as pc:
        await pc.create_index_from_backup(
            name="test-index", backup_id="bk-1", read_capacity=AUTO, timeout=-1
        )

    assert _body(route)["read_capacity"] == AUTO


@respx.mock
def test_create_drops_a_shards_only_manual_block_beside_auto(indexes: Indexes) -> None:
    route = _mock_create()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.create(
            name="test-index", schema=SCHEMA, read_capacity=LEGACY_SHARDS_WITH_AUTO, timeout=-1
        )

    assert _body(route)["read_capacity"] == AUTO


@respx.mock
def test_configure_drops_a_shards_only_manual_block_beside_auto(indexes: Indexes) -> None:
    route = _mock_configure()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.configure("test-index", read_capacity=LEGACY_SHARDS_WITH_AUTO)

    assert _body(route)["read_capacity"] == AUTO


@respx.mock
async def test_async_create_drops_a_shards_only_manual_block_beside_auto(
    async_indexes: AsyncIndexes,
) -> None:
    route = _mock_create()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        await async_indexes.create(
            name="test-index", schema=SCHEMA, read_capacity=LEGACY_SHARDS_WITH_AUTO, timeout=-1
        )

    assert _body(route)["read_capacity"] == AUTO


@respx.mock
def test_create_keeps_the_empty_manual_block_a_manual_create_needs(indexes: Indexes) -> None:
    route = _mock_create()

    with pytest.warns(DeprecationWarning, match=SHARDS_MOVED):
        indexes.create(
            name="test-index",
            schema=SCHEMA,
            read_capacity={
                "mode": "Dedicated",
                "dedicated": {"node_type": "b1", "scaling": "Manual", "manual": {"shards": 2}},
            },
            timeout=-1,
        )

    assert _body(route)["read_capacity"]["dedicated"] == {
        "node_type": "b1",
        "shards": 2,
        "scaling": "Manual",
        "manual": {},
    }


@respx.mock
def test_describe_reads_auto_bounds_and_live_replicas(indexes: Indexes) -> None:
    respx.get(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(200, json=_index())
    )

    rc = indexes.describe("test-index").read_capacity

    _assert_auto(rc)
    assert isinstance(rc, ReadCapacityDedicatedResponse)
    assert rc.dedicated.shards == 2
    assert rc.status.current_replicas == 2


@respx.mock
def test_list_reads_auto_bounds(indexes: Indexes) -> None:
    respx.get(f"{BASE_URL}/indexes").mock(
        return_value=httpx.Response(200, json={"indexes": [_index()]})
    )

    listed = list(indexes.list())

    _assert_auto(listed[0].read_capacity)


def test_auto_bounds_ignore_keys_this_sdk_does_not_know() -> None:
    described = dict(AUTO_DESCRIBED)
    described["dedicated"] = {
        **AUTO_DESCRIBED["dedicated"],
        "auto": {"min_replicas": 1, "max_replicas": 3, "target_utilization": 0.7},
    }

    model = IndexesAdapter.to_index_model(reference_dumps(_index(described)))

    _assert_auto(model.read_capacity)


def test_legacy_spec_view_carries_auto_bounds_as_a_dict() -> None:
    model = IndexesAdapter.to_index_model(reference_dumps(_index()))

    serverless = model.spec.serverless
    assert serverless is not None
    assert serverless.read_capacity is not None
    assert serverless.read_capacity["dedicated"]["auto"] == {"min_replicas": 1, "max_replicas": 3}
    assert serverless.read_capacity["dedicated"]["manual"] is None


def test_auto_bounds_repr_matches_the_configure_docstring() -> None:
    assert repr(ScalingConfigAuto(min_replicas=1, max_replicas=4)) == (
        "ScalingConfigAuto(min_replicas=1, max_replicas=4)"
    )
    assert "ScalingConfigAuto(min_replicas=1, max_replicas=4)" in (Indexes.configure.__doc__ or "")


def test_the_request_typed_dicts_are_plain_dicts() -> None:
    auto: ReadCapacityAutoScaling = {"min_replicas": 1, "max_replicas": 3}
    manual: ReadCapacityManualScaling = {"replicas": 2}
    dedicated: ReadCapacityDedicatedParams = {"scaling": "Auto", "auto": auto}
    params: ReadCapacityParams = {"mode": "Dedicated", "dedicated": dedicated}

    assert type(params) is dict
    assert type(manual) is dict
    assert ReadCapacityParams.__required_keys__ == frozenset({"mode"})
    assert ReadCapacityParams.__optional_keys__ == frozenset({"dedicated"})
    assert ReadCapacityDedicatedParams.__required_keys__ == frozenset()
    assert ReadCapacityAutoScaling.__required_keys__ == frozenset({"min_replicas", "max_replicas"})
    assert ReadCapacityManualScaling.__required_keys__ == frozenset({"replicas"})
