"""``pc.backups.restore`` on both clients, and the flat method that calls it."""

from __future__ import annotations

import inspect
import json
import warnings
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone.async_client.backups import AsyncBackups
from pinecone.client.backups import Backups
from pinecone.errors.exceptions import PineconeTimeoutError, PineconeTypeError, PineconeValueError
from pinecone.models.backups.model import CreateIndexFromBackupResponse
from pinecone.models.enums import DeletionProtection
from pinecone.models.indexes.index import IndexModel
from tests.factories import make_index_response

BASE_URL = "https://api.pinecone.io"
STARTED = {"restore_job_id": "rj-1", "index_id": "idx-1"}
EVERY_ARGUMENT: dict[str, Any] = {
    "name": "restored",
    "backup_id": "bk-1",
    "deletion_protection": DeletionProtection.ENABLED,
    "tags": {"env": "prod"},
    "read_capacity": {"mode": "OnDemand"},
    "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-west-2"},
}


@pytest.fixture(params=[Pinecone, AsyncPinecone], ids=["sync", "async"])
def pc(request: pytest.FixtureRequest) -> Any:
    return request.param(api_key="test-key")


async def _done(result: Any) -> Any:
    return await result if inspect.isawaitable(result) else result


def _restore_route() -> respx.Route:
    return respx.post(f"{BASE_URL}/backups/bk-1/create-index").mock(
        return_value=httpx.Response(202, json=STARTED)
    )


def _index(ready: bool) -> httpx.Response:
    status = {"ready": ready, "state": "Ready" if ready else "Initializing"}
    return httpx.Response(200, json=make_index_response(name="restored", status=status))


@respx.mock
async def test_restore_sends_every_argument(pc: Any) -> None:
    route = _restore_route()
    result = await _done(pc.backups.restore(**EVERY_ARGUMENT, timeout=-1))
    assert isinstance(result, CreateIndexFromBackupResponse)
    assert result.restore_job_id == "rj-1"
    request = route.calls.last.request
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {
        "name": "restored",
        "deletion_protection": "enabled",
        "tags": {"env": "prod"},
        "read_capacity": {"mode": "OnDemand"},
        "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-west-2"},
    }


@respx.mock
async def test_restore_waits_for_the_index_by_default(
    pc: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pinecone._internal.indexes_helpers.time.sleep", lambda _: None)
    monkeypatch.setattr("pinecone._internal.indexes_helpers.asyncio.sleep", AsyncMock())
    _restore_route()
    describe = respx.get(f"{BASE_URL}/indexes/restored").mock(
        side_effect=[_index(ready=False), _index(ready=True)]
    )
    result = await _done(pc.backups.restore(name="restored", backup_id="bk-1"))
    assert isinstance(result, IndexModel)
    assert result.status.ready
    assert describe.call_count == 2


@respx.mock
async def test_the_client_remembers_the_host_the_wait_found(pc: Any) -> None:
    _restore_route()
    describe = respx.get(f"{BASE_URL}/indexes/restored").mock(return_value=_index(ready=True))
    restored = await _done(pc.backups.restore(name="restored", backup_id="bk-1"))
    index = await _done(pc.index(name="restored"))
    assert index.host.endswith(restored.host)
    assert describe.call_count == 1


@respx.mock
async def test_restore_gives_up_after_the_timeout(pc: Any) -> None:
    _restore_route()
    respx.get(f"{BASE_URL}/indexes/restored").mock(return_value=_index(ready=False))
    with pytest.raises(PineconeTimeoutError, match="'restored' not ready after 0s"):
        await _done(pc.backups.restore(name="restored", backup_id="bk-1", timeout=0))


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"name": ""}, PineconeValueError, None),
        ({"backup_id": ""}, PineconeValueError, None),
        ({"name": 5}, PineconeTypeError, None),
        ({"read_capacity": {}}, PineconeValueError, None),
        ({"timeout": -5}, PineconeValueError, r"None \(wait up to 300 seconds\)"),
    ],
)
@pytest.mark.parametrize("method", ["restore", "create_index_from_backup"])
async def test_a_bad_argument_starts_no_restore(
    pc: Any, method: str, change: dict[str, Any], error: type[Exception], message: str | None
) -> None:
    target = pc.backups if method == "restore" else pc
    with respx.mock(assert_all_called=False) as router:
        with pytest.raises(error, match=message):
            await _done(getattr(target, method)(**{"name": "i", "backup_id": "b", **change}))
        assert not router.calls


@respx.mock
async def test_the_flat_method_sends_what_restore_sends(pc: Any) -> None:
    route = _restore_route()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        old = await _done(pc.create_index_from_backup(**EVERY_ARGUMENT, timeout=-1))
    new = await _done(pc.backups.restore(**EVERY_ARGUMENT, timeout=-1))
    assert old == new
    first, second = (call.request for call in route.calls)
    assert (first.method, first.url, first.content) == (second.method, second.url, second.content)


def test_both_clients_and_both_names_share_one_signature() -> None:
    signatures = {
        str(inspect.signature(method))
        for method in (
            Backups.restore,
            AsyncBackups.restore,
            Pinecone.create_index_from_backup,
            AsyncPinecone.create_index_from_backup,
        )
    }
    assert signatures == {
        "(self, *, name: 'str', backup_id: 'str', "
        "deletion_protection: 'DeletionProtection | str | None' = None, "
        "tags: 'Mapping[str, str] | None' = None, "
        "read_capacity: 'ReadCapacityParams | dict[str, Any] | None' = None, "
        "deployment: 'dict[str, Any] | None' = None, "
        "timeout: 'int | None' = None) -> 'CreateIndexFromBackupResponse | IndexModel'"
    }
