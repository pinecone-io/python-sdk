"""NaN and ±inf in an index create, configure or restore body are refused (issue #1096)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone._internal.adapters.backups_adapter import BackupsAdapter
from pinecone.errors.exceptions import PineconeValueError
from pinecone.models.backups.model import CreateIndexFromBackupRequest

HOST = "api.pinecone.io"
SCHEMA = {"fields": {"v": {"type": "dense_vector", "dimension": 2, "metric": "cosine"}}}
NON_FINITE = [float("nan"), float("inf"), float("-inf")]


def _create(pc: Any, read_capacity: dict[str, Any]) -> Any:
    return pc.indexes.create(name="a", schema=SCHEMA, read_capacity=read_capacity, timeout=-1)


def _configure(pc: Any, read_capacity: dict[str, Any]) -> Any:
    return pc.indexes.configure("a", read_capacity=read_capacity)


def _restore(pc: Any, read_capacity: dict[str, Any]) -> Any:
    return pc.create_index_from_backup(
        name="a", backup_id="b", read_capacity=read_capacity, timeout=-1
    )


OPERATIONS = [_create, _configure, _restore]


def _read_capacity(shards: float) -> dict[str, Any]:
    return {"mode": "Dedicated", "dedicated": {"shards": shards}}


@pytest.mark.parametrize("value", NON_FINITE)
@pytest.mark.parametrize("operation", OPERATIONS)
@respx.mock
def test_non_finite_read_capacity_is_refused(
    operation: Callable[[Any, dict[str, Any]], Any], value: float
) -> None:
    route = respx.route(host=HOST).mock(return_value=httpx.Response(400, json={}))
    with (
        Pinecone(api_key="test-key") as pc,
        pytest.raises(PineconeValueError) as excinfo,
    ):
        operation(pc, _read_capacity(value))
    assert excinfo.value.path == "read_capacity.dedicated.shards"
    assert not route.called


@pytest.mark.parametrize("value", NON_FINITE)
@pytest.mark.parametrize("operation", OPERATIONS)
@respx.mock
async def test_async_non_finite_read_capacity_is_refused(
    operation: Callable[[Any, dict[str, Any]], Awaitable[Any]], value: float
) -> None:
    route = respx.route(host=HOST).mock(return_value=httpx.Response(400, json={}))
    async with AsyncPinecone(api_key="test-key") as pc:
        with pytest.raises(PineconeValueError) as excinfo:
            await operation(pc, _read_capacity(value))
    assert excinfo.value.path == "read_capacity.dedicated.shards"
    assert not route.called


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, b'{"name":"a"}'),
        (
            {
                "tags": {"team": "search"},
                "deletion_protection": "enabled",
                "read_capacity": {"mode": "Dedicated", "dedicated": {"shards": 2, "note": None}},
                "deployment": {"deployment_type": "byoc", "environment": "e"},
            },
            b'{"name":"a","tags":{"team":"search"},"deletion_protection":"enabled",'
            b'"read_capacity":{"mode":"Dedicated","dedicated":{"shards":2,"note":null}},'
            b'"deployment":{"deployment_type":"byoc","environment":"e"}}',
        ),
        ({"tags": {1: "x"}}, b'{"name":"a","tags":{"1":"x"}}'),
    ],
)
def test_valid_restore_body_is_unchanged(kwargs: dict[str, Any], expected: bytes) -> None:
    request = CreateIndexFromBackupRequest(name="a", **kwargs)
    assert BackupsAdapter.to_create_index_from_backup_request(request) == expected
