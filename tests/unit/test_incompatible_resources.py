"""Resources API version 2026-10 can't describe: left out of lists, listed on ``.incompatible``."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
import respx

from pinecone import (
    AsyncPinecone,
    FailedPreconditionError,
    IncompatibleBackup,
    IncompatibleBackupSchedule,
    IncompatibleCollection,
    IncompatibleIndex,
    IncompatibleResourceWarning,
    IncompatibleRestoreJob,
    Pinecone,
)
from pinecone._internal import incompatible_warning
from pinecone._internal.constants import DEFAULT_BASE_URL
from pinecone.models.incompatible import IncompatibleResource

BASE = DEFAULT_BASE_URL

INDEX: dict[str, Any] = {
    "name": "movies",
    "host": "movies-abc.svc.pinecone.io",
    "status": {"ready": True, "state": "Ready"},
    "deletion_protection": "disabled",
    "schema": {"fields": {"e": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}},
    "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
}

COLLECTION: dict[str, Any] = {"name": "snap", "status": "Ready", "environment": "us-east1-gcp"}

BACKUP: dict[str, Any] = {
    "backup_id": "bk-1",
    "source_index_name": "movies",
    "source_index_id": "idx-1",
    "status": "Ready",
    "cloud": "aws",
    "region": "us-east-1",
    "created_at": "2026-10-01T00:00:00Z",
}

RESTORE_JOB: dict[str, Any] = {
    "restore_job_id": "rj-1",
    "backup_id": "bk-1",
    "target_index_name": "restored",
    "target_index_id": "idx-2",
    "status": "Completed",
    "created_at": "2026-10-01T00:00:00Z",
}

SCHEDULE: dict[str, Any] = {
    "schedule_id": "sched-1",
    "name": "nightly",
    "index_id": "idx-1",
    "project_id": "proj-1",
    "schedule_type": "time-based",
    "frequency": "daily",
    "retention_expire_after_days": 30,
    "enabled": True,
    "created_at": "2026-10-01T00:00:00Z",
}

INCOMPATIBLE_412: dict[str, Any] = {
    "error": {
        "code": "FAILED_PRECONDITION",
        "message": "Index 'docs-v2' uses features that API version 2026-10 can't represent.",
        "reason": "RESOURCE_INCOMPATIBLE_WITH_API_VERSION",
        "details": {"minimum_api_version": "2027-04"},
    },
    "status": 412,
}


def entry(id_field: str, value: str, **extra: Any) -> dict[str, Any]:
    return {
        id_field: value,
        "minimum_api_version": "2027-04",
        "preview_api_version": None,
        "message": f"{value} uses features that API version 2026-10 can't represent.",
        **extra,
    }


@dataclass(frozen=True)
class Listing:
    path: str
    items_key: str
    item: dict[str, Any]
    item_id: str
    incompatible_key: str
    entry_type: type[IncompatibleResource]
    sync_call: Callable[[Pinecone], Any]
    async_call: Callable[[AsyncPinecone], Any]
    paginated: bool = False
    legacy_key: str | None = None


LISTINGS: dict[str, Listing] = {
    "indexes.list": Listing(
        "/indexes",
        "indexes",
        INDEX,
        "movies",
        "incompatible_indexes",
        IncompatibleIndex,
        lambda pc: pc.indexes.list(),
        lambda apc: apc.indexes.list(),
        paginated=True,
    ),
    "list_indexes": Listing(
        "/indexes",
        "indexes",
        INDEX,
        "movies",
        "incompatible_indexes",
        IncompatibleIndex,
        lambda pc: pc.list_indexes(),
        lambda apc: apc.list_indexes(),
    ),
    "collections.list": Listing(
        "/collections",
        "collections",
        COLLECTION,
        "snap",
        "incompatible_collections",
        IncompatibleCollection,
        lambda pc: pc.collections.list(),
        lambda apc: apc.collections.list(),
    ),
    "backups.list": Listing(
        "/backups",
        "data",
        BACKUP,
        "bk-1",
        "incompatible_data",
        IncompatibleBackup,
        lambda pc: pc.backups.list(),
        lambda apc: apc.backups.list(),
        legacy_key="incompatible_backups",
    ),
    "indexes.list_backups": Listing(
        "/indexes/movies/backups",
        "data",
        BACKUP,
        "bk-1",
        "incompatible_data",
        IncompatibleBackup,
        lambda pc: pc.indexes.list_backups("movies"),
        lambda apc: apc.indexes.list_backups("movies"),
        paginated=True,
        legacy_key="incompatible_backups",
    ),
    "restore_jobs.list": Listing(
        "/restore-jobs",
        "data",
        RESTORE_JOB,
        "rj-1",
        "incompatible_data",
        IncompatibleRestoreJob,
        lambda pc: pc.restore_jobs.list(),
        lambda apc: apc.restore_jobs.list(),
        legacy_key="incompatible_restore_jobs",
    ),
    "backup_schedules.list": Listing(
        "/indexes/movies/backup-schedules",
        "data",
        SCHEDULE,
        "sched-1",
        "incompatible_data",
        IncompatibleBackupSchedule,
        lambda pc: pc.backup_schedules.list(index_name="movies"),
        lambda apc: apc.backup_schedules.list(index_name="movies"),
    ),
    "backup_schedules.iter_schedules": Listing(
        "/indexes/movies/backup-schedules",
        "data",
        SCHEDULE,
        "sched-1",
        "incompatible_data",
        IncompatibleBackupSchedule,
        lambda pc: pc.backup_schedules.iter_schedules(index_name="movies"),
        lambda apc: apc.backup_schedules.iter_schedules(index_name="movies"),
        paginated=True,
    ),
    "backup_schedules.history": Listing(
        "/backup-schedules/sched-1/history",
        "data",
        BACKUP,
        "bk-1",
        "incompatible_data",
        IncompatibleBackup,
        lambda pc: pc.backup_schedules.history(schedule_id="sched-1"),
        lambda apc: apc.backup_schedules.history(schedule_id="sched-1"),
    ),
    "backup_schedules.iter_history": Listing(
        "/backup-schedules/sched-1/history",
        "data",
        BACKUP,
        "bk-1",
        "incompatible_data",
        IncompatibleBackup,
        lambda pc: pc.backup_schedules.iter_history(schedule_id="sched-1"),
        lambda apc: apc.backup_schedules.iter_history(schedule_id="sched-1"),
        paginated=True,
    ),
}
PAGINATED = [name for name, listing in LISTINGS.items() if listing.paginated]
WITH_LEGACY_KEY = [name for name, listing in LISTINGS.items() if listing.legacy_key]


@pytest.fixture(autouse=True)
def _fresh_warning_state() -> Iterator[None]:
    incompatible_warning._warned.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IncompatibleResourceWarning)
        yield
    incompatible_warning._warned.clear()


@pytest.fixture
def pc() -> Iterator[Pinecone]:
    client = Pinecone(api_key="test-key")
    yield client
    client.close()


@pytest.fixture
async def apc() -> AsyncIterator[AsyncPinecone]:
    client = AsyncPinecone(api_key="test-key")
    yield client
    await client.close()


def _mock_get(path: str, body: Any) -> respx.Route:
    return respx.get(f"{BASE}{path}").mock(return_value=httpx.Response(200, json=body))


def _item_id(item: Any) -> str:
    for field in ("restore_job_id", "schedule_id", "backup_id", "name"):
        if field in type(item).__struct_fields__:
            return str(getattr(item, field))
    raise AssertionError(f"no identifier on {item!r}")


async def _walk_async(call_result: Any) -> tuple[Any, list[Any]]:
    result = await call_result if inspect.isawaitable(call_result) else call_result
    if hasattr(result, "__aiter__"):
        return result, [item async for item in result]
    return result, list(result)


def _messy(id_field: str) -> list[Any]:
    return [
        None,
        {},
        5,
        "a string",
        [id_field],
        {id_field: 3},
        {id_field: ""},
        {"message": "no identifier"},
        entry(id_field, "kept-1", future_field={"x": [1, None]}),
        {id_field: "kept-2"},
        {id_field: "kept-3", "minimum_api_version": 2027, "message": None},
    ]


KEPT = ["kept-1", "kept-2", "kept-3"]


def _assert_messy_result(listing: Listing, result: Any, items: list[Any]) -> None:
    assert [_item_id(item) for item in items] == [listing.item_id]
    assert [e.resource_id for e in result.incompatible] == KEPT
    assert all(type(e) is listing.entry_type for e in result.incompatible)
    first, bare, odd = result.incompatible
    assert first.minimum_api_version == "2027-04"
    assert (bare.minimum_api_version, bare.preview_api_version, bare.message) == (None, None, "")
    assert (odd.minimum_api_version, odd.message) == (None, "")


@pytest.mark.parametrize("name", list(LISTINGS))
@respx.mock
def test_list_holds_only_representable_items_and_reports_the_rest(pc: Pinecone, name: str) -> None:
    listing = LISTINGS[name]
    messy = _messy(listing.entry_type._id_field)
    _mock_get(listing.path, {listing.items_key: [listing.item], listing.incompatible_key: messy})

    result = listing.sync_call(pc)
    items = list(result)

    _assert_messy_result(listing, result, items)


@pytest.mark.parametrize("name", list(LISTINGS))
@respx.mock
async def test_async_list_holds_only_representable_items_and_reports_the_rest(
    apc: AsyncPinecone, name: str
) -> None:
    listing = LISTINGS[name]
    messy = _messy(listing.entry_type._id_field)
    _mock_get(listing.path, {listing.items_key: [listing.item], listing.incompatible_key: messy})

    result, items = await _walk_async(listing.async_call(apc))

    _assert_messy_result(listing, result, items)


ODD_LISTS: list[Any] = [None, "oops", {"name": "x"}, 7, True, []]


@pytest.mark.parametrize("incompatible", [*ODD_LISTS, "absent"], ids=repr)
@pytest.mark.parametrize("name", list(LISTINGS))
@respx.mock
def test_a_missing_or_malformed_list_reads_as_empty_and_never_raises(
    pc: Pinecone, name: str, incompatible: Any
) -> None:
    listing = LISTINGS[name]
    body: dict[str, Any] = {listing.items_key: [listing.item]}
    if incompatible != "absent":
        body[listing.incompatible_key] = incompatible
    _mock_get(listing.path, body)

    with warnings.catch_warnings():
        warnings.simplefilter("error", IncompatibleResourceWarning)
        result = listing.sync_call(pc)
        items = list(result)

    assert [_item_id(item) for item in items] == [listing.item_id]
    assert result.incompatible == []


@pytest.mark.parametrize("incompatible", ODD_LISTS, ids=repr)
@pytest.mark.parametrize("name", list(LISTINGS))
@respx.mock
async def test_async_a_malformed_list_reads_as_empty_and_never_raises(
    apc: AsyncPinecone, name: str, incompatible: Any
) -> None:
    listing = LISTINGS[name]
    _mock_get(
        listing.path,
        {listing.items_key: [listing.item], listing.incompatible_key: incompatible},
    )

    result, items = await _walk_async(listing.async_call(apc))

    assert [_item_id(item) for item in items] == [listing.item_id]
    assert result.incompatible == []


@pytest.mark.parametrize("name", WITH_LEGACY_KEY)
@respx.mock
def test_the_legacy_key_is_read_and_the_new_key_wins(pc: Pinecone, name: str) -> None:
    listing = LISTINGS[name]
    assert listing.legacy_key is not None
    id_field = listing.entry_type._id_field
    respx.get(f"{BASE}{listing.path}").mock(
        side_effect=[
            httpx.Response(200, json={"data": [], listing.legacy_key: [entry(id_field, "old")]}),
            httpx.Response(
                200,
                json={
                    "data": [],
                    listing.incompatible_key: [entry(id_field, "new")],
                    listing.legacy_key: [entry(id_field, "old")],
                },
            ),
        ]
    )

    first = listing.sync_call(pc)
    list(first)
    second = listing.sync_call(pc)
    list(second)

    assert [e.resource_id for e in first.incompatible] == ["old"]
    assert [e.resource_id for e in second.incompatible] == ["new"]


@pytest.mark.parametrize("name", [name for name in PAGINATED if name != "indexes.list"])
@respx.mock
def test_a_paginator_collects_across_pages_and_walks_past_an_empty_page(
    pc: Pinecone, name: str
) -> None:
    listing = LISTINGS[name]
    id_field = listing.entry_type._id_field
    respx.get(f"{BASE}{listing.path}").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "data": [],
                    listing.incompatible_key: [entry(id_field, "p1")],
                    "pagination": {"next": "t2"},
                },
            ),
            httpx.Response(
                200,
                json={
                    "data": [listing.item],
                    listing.incompatible_key: [entry(id_field, "p2")],
                },
            ),
            httpx.Response(200, json={"data": [listing.item]}),
        ]
    )

    paginator = listing.sync_call(pc)
    assert paginator.incompatible == []
    items = list(paginator)

    assert [_item_id(item) for item in items] == [listing.item_id]
    assert [e.resource_id for e in paginator.incompatible] == ["p1", "p2"]
    assert "+2 incompatible" in repr(paginator)

    list(paginator)
    assert paginator.incompatible == []


@pytest.mark.parametrize("name", PAGINATED)
@respx.mock
def test_each_page_carries_its_own_incompatible_entries(pc: Pinecone, name: str) -> None:
    listing = LISTINGS[name]
    id_field = listing.entry_type._id_field
    _mock_get(
        listing.path,
        {listing.items_key: [listing.item], listing.incompatible_key: [entry(id_field, "x")]},
    )

    pages = list(listing.sync_call(pc).pages())

    assert [[e.resource_id for e in page.incompatible] for page in pages] == [["x"]]


@pytest.mark.parametrize("name", [n for n in LISTINGS if not LISTINGS[n].paginated])
@respx.mock
def test_to_dict_lists_incompatible_entries_only_when_there_are_some(
    pc: Pinecone, name: str
) -> None:
    listing = LISTINGS[name]
    id_field = listing.entry_type._id_field
    respx.get(f"{BASE}{listing.path}").mock(
        side_effect=[
            httpx.Response(200, json={listing.items_key: [listing.item]}),
            httpx.Response(
                200,
                json={
                    listing.items_key: [listing.item],
                    listing.incompatible_key: [entry(id_field, "x")],
                },
            ),
        ]
    )

    without = listing.sync_call(pc).to_dict()
    with_entry = listing.sync_call(pc).to_dict()

    assert "incompatible" not in without
    assert [e[id_field] for e in with_entry["incompatible"]] == ["x"]


@respx.mock
def test_list_incompatible_returns_just_the_entries_without_warning(pc: Pinecone) -> None:
    _mock_get("/indexes", {"indexes": [INDEX], "incompatible_indexes": _messy("name")})
    _mock_get(
        "/collections",
        {"collections": [COLLECTION], "incompatible_collections": _messy("name")},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", IncompatibleResourceWarning)
        indexes = pc.indexes.list_incompatible()
        collections = pc.collections.list_incompatible()

    assert [e.name for e in indexes] == KEPT
    assert [e.name for e in collections] == KEPT


@respx.mock
async def test_async_list_incompatible_returns_just_the_entries_without_warning(
    apc: AsyncPinecone,
) -> None:
    _mock_get("/indexes", {"indexes": [INDEX], "incompatible_indexes": "oops"})
    _mock_get("/collections", {"collections": [], "incompatible_collections": _messy("name")})

    with warnings.catch_warnings():
        warnings.simplefilter("error", IncompatibleResourceWarning)
        indexes = await apc.indexes.list_incompatible()
        collections = await apc.collections.list_incompatible()

    assert indexes == []
    assert [e.name for e in collections] == KEPT


@pytest.mark.parametrize(
    ("path", "call"),
    [
        ("/indexes/docs-v2", lambda pc: pc.indexes.describe("docs-v2")),
        ("/collections/archive-2025", lambda pc: pc.collections.describe("archive-2025")),
        ("/backups/bk-2027", lambda pc: pc.backups.describe(backup_id="bk-2027")),
        ("/restore-jobs/rj-2027", lambda pc: pc.restore_jobs.describe(job_id="rj-2027")),
        (
            "/backup-schedules/sched-2027",
            lambda pc: pc.backup_schedules.describe(schedule_id="sched-2027"),
        ),
    ],
)
@respx.mock
def test_describing_an_incompatible_resource_raises_failed_precondition(
    pc: Pinecone, path: str, call: Any
) -> None:
    respx.get(f"{BASE}{path}").mock(return_value=httpx.Response(412, json=INCOMPATIBLE_412))

    with pytest.raises(FailedPreconditionError) as exc_info:
        call(pc)

    assert exc_info.value.status_code == 412
    assert "can't represent" in str(exc_info.value)


@respx.mock
async def test_async_describing_an_incompatible_index_raises_failed_precondition(
    apc: AsyncPinecone,
) -> None:
    respx.get(f"{BASE}/indexes/docs-v2").mock(
        return_value=httpx.Response(412, json=INCOMPATIBLE_412)
    )

    with pytest.raises(FailedPreconditionError):
        await apc.indexes.describe("docs-v2")


@respx.mock
def test_deleting_an_incompatible_index_still_works(pc: Pinecone) -> None:
    route = respx.delete(f"{BASE}/indexes/docs-v2").mock(return_value=httpx.Response(202))

    pc.indexes.delete("docs-v2", timeout=-1)

    assert route.called


INCOMPATIBLE_THEN_GONE = [
    httpx.Response(412, json=INCOMPATIBLE_412),
    httpx.Response(412, json=INCOMPATIBLE_412),
    httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}}),
]


@pytest.mark.parametrize(
    "call",
    [lambda pc: pc.indexes.delete("docs-v2"), lambda pc: pc.delete_index("docs-v2")],
    ids=["indexes.delete", "delete_index"],
)
@respx.mock
def test_deleting_an_incompatible_index_waits_through_failed_precondition(
    pc: Pinecone, call: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pinecone.client.indexes.time.sleep", lambda _: None)
    deleted = respx.delete(f"{BASE}/indexes/docs-v2").mock(return_value=httpx.Response(202))
    described = respx.get(f"{BASE}/indexes/docs-v2").mock(side_effect=INCOMPATIBLE_THEN_GONE)

    assert call(pc) is None

    assert deleted.call_count == 1
    assert described.call_count == 3


@pytest.mark.parametrize(
    "call",
    [lambda apc: apc.indexes.delete("docs-v2"), lambda apc: apc.delete_index("docs-v2")],
    ids=["indexes.delete", "delete_index"],
)
@respx.mock
async def test_async_deleting_an_incompatible_index_waits_through_failed_precondition(
    apc: AsyncPinecone, call: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("pinecone.async_client.indexes.asyncio.sleep", _no_sleep)
    deleted = respx.delete(f"{BASE}/indexes/docs-v2").mock(return_value=httpx.Response(202))
    described = respx.get(f"{BASE}/indexes/docs-v2").mock(side_effect=INCOMPATIBLE_THEN_GONE)

    assert await call(apc) is None

    assert deleted.call_count == 1
    assert described.call_count == 3


@respx.mock
def test_an_incompatible_index_exists(pc: Pinecone) -> None:
    respx.get(f"{BASE}/indexes/docs-v2").mock(
        return_value=httpx.Response(412, json=INCOMPATIBLE_412)
    )

    assert pc.indexes.exists("docs-v2") is True


@respx.mock
async def test_async_an_incompatible_index_exists(apc: AsyncPinecone) -> None:
    respx.get(f"{BASE}/indexes/docs-v2").mock(
        return_value=httpx.Response(412, json=INCOMPATIBLE_412)
    )

    assert await apc.indexes.exists("docs-v2") is True
