"""Both restore methods refuse bad tags before sending, sync and async."""

from __future__ import annotations

import functools
import json
from collections.abc import Awaitable, Callable
from types import MappingProxyType
from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone.errors.exceptions import PineconeError, PineconeTypeError, PineconeValueError

HOST = "https://api.test.pinecone.io"
RESTORE_URL = f"{HOST}/backups/bk-1/create-index"
ACCEPTED = httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "idx-1"})

Restore = Callable[..., Awaitable[Any]]


async def _restore_sync(flat: bool, **kwargs: Any) -> Any:
    with Pinecone(api_key="k", host=HOST) as pc:
        call = pc.create_index_from_backup if flat else pc.backups.restore
        return call(name="a", backup_id="bk-1", timeout=-1, **kwargs)


async def _restore_async(flat: bool, **kwargs: Any) -> Any:
    async with AsyncPinecone(api_key="k", host=HOST) as pc:
        call = pc.create_index_from_backup if flat else pc.backups.restore
        return await call(name="a", backup_id="bk-1", timeout=-1, **kwargs)


@pytest.fixture(params=[False, True], ids=["restore", "create_index_from_backup"])
def flat(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture(params=[_restore_sync, _restore_async], ids=["sync", "async"])
def restore(request: pytest.FixtureRequest, flat: bool) -> Restore:
    return functools.partial(request.param, flat)


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        pytest.param(["prod"], "tags must be a mapping of str to str, got list", id="list"),
        pytest.param([], "tags must be a mapping of str to str, got list", id="empty-list"),
        pytest.param("", "tags must be a mapping of str to str, got str", id="empty-str"),
        pytest.param(
            [("team", "search")], "tags must be a mapping of str to str, got list", id="pairs"
        ),
        pytest.param({"team": 1}, "Tag value for key 'team' must be str, got int", id="int-value"),
        pytest.param(
            {"team": None}, "Tag value for key 'team' must be str, got NoneType", id="none-value"
        ),
        pytest.param({1: "a"}, "Tag keys must be str, got int", id="int-key"),
    ],
)
async def test_wrong_typed_tags_raise_a_type_error(
    restore: Restore, tags: Any, message: str
) -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(RESTORE_URL).mock(return_value=ACCEPTED)
        with pytest.raises(PineconeTypeError) as excinfo:
            await restore(tags=tags)
    assert isinstance(excinfo.value, PineconeError)
    assert isinstance(excinfo.value, TypeError)
    assert message in str(excinfo.value)
    assert not route.called


async def test_tags_over_a_limit_raise_a_value_error(restore: Restore) -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(RESTORE_URL).mock(return_value=ACCEPTED)
        with pytest.raises(PineconeValueError, match="'bad key' has invalid characters"):
            await restore(tags={"bad key": "x"})
    assert not route.called


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({}, {"name": "a"}, id="omitted"),
        pytest.param({"tags": None}, {"name": "a"}, id="none"),
        pytest.param({"tags": {}}, {"name": "a", "tags": {}}, id="empty-drops-backup-tags"),
        pytest.param(
            {"tags": MappingProxyType({"team": "search", "owner": ""})},
            {"name": "a", "tags": {"team": "search", "owner": ""}},
            id="non-dict-mapping",
        ),
    ],
)
async def test_valid_tags_are_sent_as_given(
    restore: Restore, kwargs: dict[str, Any], expected: dict[str, Any]
) -> None:
    with respx.mock() as router:
        route = router.post(RESTORE_URL).mock(return_value=ACCEPTED)
        await restore(**kwargs)
        assert json.loads(route.calls.last.request.content) == expected
