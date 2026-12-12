"""``replicas: 0`` reaches the wire unchanged on create, configure and restore.

The SDK must send ``0`` as given, never drop it as falsy or refuse it
client-side. Covers sync and async.
"""

from __future__ import annotations

from typing import Any

import httpx
import orjson
import pytest
import respx

from pinecone._client import Pinecone
from pinecone.async_client.pinecone import AsyncPinecone
from tests.factories import make_index_response

BASE_URL = "https://api.pinecone.io"


def _zero_replicas() -> dict[str, Any]:
    return {
        "mode": "Dedicated",
        "dedicated": {
            "node_type": "b1",
            "shards": 1,
            "scaling": "Manual",
            "manual": {"replicas": 0},
        },
    }


def _sent_replicas(route: respx.Route) -> Any:
    body = orjson.loads(route.calls.last.request.content)
    return body["read_capacity"]["dedicated"]["manual"]["replicas"]


def _mock_routes() -> dict[str, respx.Route]:
    index = make_index_response(name="zero-replicas")
    return {
        "create": respx.post(f"{BASE_URL}/indexes").mock(
            return_value=httpx.Response(201, json=index)
        ),
        "configure": respx.patch(f"{BASE_URL}/indexes/zero-replicas").mock(
            return_value=httpx.Response(200, json=index)
        ),
        "restore": respx.post(f"{BASE_URL}/backups/bk-1/create-index").mock(
            return_value=httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "i-1"})
        ),
        "describe": respx.get(f"{BASE_URL}/indexes/zero-replicas").mock(
            return_value=httpx.Response(200, json=index)
        ),
    }


_SCHEMA = {"fields": {"v": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}}


@pytest.mark.parametrize("operation", ["create", "configure", "restore"])
@respx.mock
def test_sync_sends_zero_replicas(operation: str) -> None:
    routes = _mock_routes()
    pc = Pinecone(api_key="test-key")

    if operation == "create":
        pc.indexes.create(
            name="zero-replicas", schema=_SCHEMA, read_capacity=_zero_replicas(), timeout=-1
        )
    elif operation == "configure":
        pc.indexes.configure("zero-replicas", read_capacity=_zero_replicas())
    else:
        pc.create_index_from_backup(
            name="zero-replicas", backup_id="bk-1", read_capacity=_zero_replicas(), timeout=-1
        )

    assert _sent_replicas(routes[operation]) == 0


@pytest.mark.parametrize("operation", ["create", "configure", "restore"])
@respx.mock
async def test_async_sends_zero_replicas(operation: str) -> None:
    routes = _mock_routes()
    async with AsyncPinecone(api_key="test-key") as pc:
        if operation == "create":
            await pc.indexes.create(
                name="zero-replicas", schema=_SCHEMA, read_capacity=_zero_replicas(), timeout=-1
            )
        elif operation == "configure":
            await pc.indexes.configure("zero-replicas", read_capacity=_zero_replicas())
        else:
            await pc.create_index_from_backup(
                name="zero-replicas", backup_id="bk-1", read_capacity=_zero_replicas(), timeout=-1
            )

    assert _sent_replicas(routes[operation]) == 0
