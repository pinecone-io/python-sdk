"""Every printed form of a list result shows its incompatible resources and never raises."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import pytest
from IPython.lib.pretty import pretty

from pinecone import (
    IncompatibleBackup,
    IncompatibleBackupSchedule,
    IncompatibleCollection,
    IncompatibleIndex,
    IncompatibleRestoreJob,
)
from pinecone._internal.adapters._incompatible import pop_incompatible
from pinecone.models.backups.list import (
    BackupList,
    BackupScheduleHistoryList,
    BackupScheduleList,
    RestoreJobList,
)
from pinecone.models.collections.list import CollectionList
from pinecone.models.incompatible import IncompatibleResource
from pinecone.models.indexes.list import IndexList
from pinecone.models.pagination import AsyncPaginator, Page, Paginator

LONG = "idx-" + "x" * 300
NON_ASCII = "índice-数据-🚀"


def _entries(item_type: type[IncompatibleResource], raw: list[dict[str, Any]]) -> list[Any]:
    return pop_incompatible({"k": raw}, "k", item_type)


def _raw(id_field: str, value: str, **extra: Any) -> dict[str, Any]:
    return {
        id_field: value,
        "minimum_api_version": "2027-04",
        "preview_api_version": None,
        "message": "uses features this API version can't represent",
        **extra,
    }


CASES: dict[str, Callable[[str], list[dict[str, Any]]]] = {
    "zero": lambda f: [],
    "one": lambda f: [_raw(f, "only-one")],
    "many": lambda f: [_raw(f, f"res-{i}") for i in range(15)],
    "missing optional fields": lambda f: [{f: "bare"}],
    "unknown extra fields": lambda f: [_raw(f, "extra", later_field={"x": [1]}, other=None)],
    "optional field of the wrong type": lambda f: [{f: "odd", "minimum_api_version": 2027}],
    "long name": lambda f: [_raw(f, LONG)],
    "non-ASCII name": lambda f: [_raw(f, NON_ASCII)],
}

WRAPPERS: dict[str, tuple[Callable[[list[Any]], Any], type[IncompatibleResource]]] = {
    "IndexList": (lambda inc: IndexList([], incompatible=inc), IncompatibleIndex),
    "CollectionList": (lambda inc: CollectionList([], incompatible=inc), IncompatibleCollection),
    "BackupList": (lambda inc: BackupList([], incompatible=inc), IncompatibleBackup),
    "RestoreJobList": (lambda inc: RestoreJobList([], incompatible=inc), IncompatibleRestoreJob),
    "BackupScheduleList": (
        lambda inc: BackupScheduleList([], incompatible=inc),
        IncompatibleBackupSchedule,
    ),
    "BackupScheduleHistoryList": (
        lambda inc: BackupScheduleHistoryList([], incompatible=inc),
        IncompatibleBackup,
    ),
    "Paginator": (lambda inc: _walked_paginator(inc), IncompatibleIndex),
    "AsyncPaginator": (lambda inc: _walked_async_paginator(inc), IncompatibleIndex),
}


def _walked_paginator(incompatible: list[Any]) -> Paginator[Any]:
    paginator: Paginator[Any] = Paginator(
        fetch_page=lambda token: Page(items=[], pagination_token=None, incompatible=incompatible)
    )
    paginator.to_list()
    return paginator


def _walked_async_paginator(incompatible: list[Any]) -> AsyncPaginator[Any]:
    import asyncio

    async def fetch(token: str | None) -> Page[Any]:
        return Page(items=[], pagination_token=None, incompatible=incompatible)

    paginator: AsyncPaginator[Any] = AsyncPaginator(fetch_page=fetch)
    asyncio.run(paginator.to_list())
    return paginator


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("wrapper", list(WRAPPERS))
def test_every_printed_form_shows_the_incompatible_resources(wrapper: str, case: str) -> None:
    build, item_type = WRAPPERS[wrapper]
    entries = _entries(item_type, CASES[case](item_type._id_field))
    result = build(entries)

    text_forms = [repr(result), str(result), pretty(result)]
    rich = result._repr_html_()

    assert result.incompatible == entries
    assert all(isinstance(form, str) and form for form in [*text_forms, rich])
    assert "display error" not in pretty(result) + rich
    if not entries:
        assert all("incompatible" not in form for form in text_forms)
        assert "Not listed" not in rich
        return
    assert all(f"+{len(entries)} incompatible" in form for form in text_forms)
    shown = entries[:10]
    for entry in shown:
        name = entry.resource_id[:60]
        assert name in pretty(result)
        assert html.escape(name) in rich
    if len(entries) > 10:
        assert f"...and {len(entries) - 10} more" in pretty(result)
        assert f"...and {len(entries) - 10} more" in rich
        assert entries[-1].resource_id not in pretty(result)


def test_a_long_name_is_cut_in_the_rich_forms_but_kept_on_the_entry() -> None:
    page = BackupList([], incompatible=_entries(IncompatibleBackup, [_raw("backup_id", LONG)]))

    assert page.incompatible[0].backup_id == LONG
    assert LONG not in pretty(page)
    assert LONG[:60] + "..." in pretty(page)


def test_an_entry_with_no_api_version_says_so() -> None:
    page = BackupList([], incompatible=[IncompatibleBackup(backup_id="bk-future")])

    assert "bk-future (no public API version yet)" in pretty(page)
    assert "needs API version" not in page._repr_html_()


def test_markup_in_a_name_is_escaped_in_html() -> None:
    page = BackupList([], incompatible=[IncompatibleBackup(backup_id="<script>x</script>")])

    rich = page._repr_html_()

    assert "<script>" not in rich
    assert "&lt;script&gt;" in rich


class _Hostile:
    @property
    def resource_id(self) -> str:
        raise RuntimeError("boom")

    @property
    def minimum_api_version(self) -> str:
        raise RuntimeError("boom")


class _Unsized:
    def __len__(self) -> int:
        raise RuntimeError("boom")

    def __iter__(self) -> Any:
        raise RuntimeError("boom")


@pytest.mark.parametrize("incompatible", [[_Hostile()], _Unsized()], ids=["entry", "container"])
def test_printing_never_raises_whatever_the_entries_hold(incompatible: Any) -> None:
    page = BackupList([], incompatible=incompatible)

    for form in (repr(page), str(page), pretty(page), page._repr_html_()):
        assert isinstance(form, str)


def test_an_unfetched_paginator_prints_without_a_count() -> None:
    paginator: Paginator[Any] = Paginator(
        fetch_page=lambda token: Page(items=[], pagination_token=None)
    )

    assert repr(paginator) == "Paginator(has_more=None)"
    assert paginator.incompatible == []
    assert "Incompatible" in paginator._repr_html_()
