"""IncompatibleResourceWarning: once per resource type per process, fixed text, opt-in errors."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest
import respx

import pinecone
from pinecone import AsyncPinecone, IncompatibleResourceWarning, Pinecone
from pinecone._internal import incompatible_warning
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION, DEFAULT_BASE_URL
from pinecone._internal.incompatible_warning import incompatible_message

BASE = DEFAULT_BASE_URL


def _entry(id_field: str, value: str) -> dict[str, Any]:
    return {id_field: value, "minimum_api_version": "2027-04", "preview_api_version": None}


LISTS: dict[str, tuple[str, dict[str, Any], Callable[[Pinecone], Any]]] = {
    "indexes": (
        "/indexes",
        {"indexes": [], "incompatible_indexes": [_entry("name", "docs-v2")]},
        lambda pc: list(pc.indexes.list()),
    ),
    "collections": (
        "/collections",
        {"collections": [], "incompatible_collections": [_entry("name", "archive")]},
        lambda pc: pc.collections.list(),
    ),
    "backups": (
        "/backups",
        {"data": [], "incompatible_data": [_entry("backup_id", "bk-2027")]},
        lambda pc: pc.backups.list(),
    ),
    "restore jobs": (
        "/restore-jobs",
        {"data": [], "incompatible_data": [_entry("restore_job_id", "rj-2027")]},
        lambda pc: pc.restore_jobs.list(),
    ),
    "backup schedules": (
        "/indexes/movies/backup-schedules",
        {"data": [], "incompatible_data": [_entry("schedule_id", "sched-2027")]},
        lambda pc: pc.backup_schedules.list(index_name="movies"),
    ),
}


@pytest.fixture(autouse=True)
def _fresh_warning_state() -> Iterator[None]:
    incompatible_warning._warned.clear()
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


@pytest.fixture
def stubs() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        for path, body, _ in LISTS.values():
            router.get(f"{BASE}{path}").mock(return_value=httpx.Response(200, json=body))
        router.get(f"{BASE}/backup-schedules/sched-1/history").mock(
            return_value=httpx.Response(
                200, json={"data": [], "incompatible_data": [_entry("backup_id", "bk-h")]}
            )
        )
        yield router


def _ours(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in caught if issubclass(w.category, IncompatibleResourceWarning)]


def test_the_warning_is_exported_and_is_a_user_warning() -> None:
    assert pinecone.IncompatibleResourceWarning is IncompatibleResourceWarning
    assert issubclass(IncompatibleResourceWarning, UserWarning)
    assert "IncompatibleResourceWarning" in pinecone.__all__


@pytest.mark.usefixtures("stubs")
def test_each_resource_type_warns_once_however_often_it_is_listed(pc: Pinecone) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            for _path, _body, call in LISTS.values():
                call(pc)

    messages = [str(w.message) for w in _ours(caught)]
    assert messages == [incompatible_message(kind) for kind in LISTS]


@pytest.mark.usefixtures("stubs")
def test_schedule_history_counts_as_backups(pc: Pinecone) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pc.backup_schedules.history(schedule_id="sched-1")
        pc.backups.list()

    assert [str(w.message) for w in _ours(caught)] == [incompatible_message("backups")]


@pytest.mark.parametrize("kind", list(incompatible_warning._RESOURCE_TYPES))
def test_the_text_is_fixed_names_the_type_and_says_what_to_do(kind: str) -> None:
    message = incompatible_message(kind)

    assert f"Some {kind} in this project" in message
    assert "not included in list results" in message
    assert ".incompatible" in message
    assert message.endswith(
        "Upgrade the Pinecone SDK to work with those that name a `minimum_api_version`."
    )
    assert not any(ch.isdigit() for ch in message.replace(CONTROL_PLANE_API_VERSION, ""))


def test_the_text_does_not_depend_on_how_many_were_left_out() -> None:
    texts = set()
    for count in (1, 5):
        incompatible_warning._warned.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            incompatible_warning.warn_incompatible("backups", [object()] * count)
        texts.add(str(_ours(caught)[0].message))

    assert len(texts) == 1


@pytest.mark.usefixtures("stubs")
@pytest.mark.parametrize("kind", list(LISTS))
def test_an_error_filter_makes_every_such_list_call_raise(pc: Pinecone, kind: str) -> None:
    call = LISTS[kind][2]

    with warnings.catch_warnings():
        warnings.simplefilter("error", IncompatibleResourceWarning)
        for _ in range(2):
            with pytest.raises(IncompatibleResourceWarning, match=f"Some {kind} in this project"):
                call(pc)


@pytest.mark.usefixtures("stubs")
def test_an_error_filter_turned_on_after_the_warning_was_shown_still_raises(
    pc: Pinecone,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        list(pc.indexes.list())
        list(pc.indexes.list())
        assert len(_ours(caught)) == 1

        warnings.simplefilter("error", IncompatibleResourceWarning)
        for _ in range(2):
            with pytest.raises(IncompatibleResourceWarning):
                list(pc.indexes.list())


@pytest.mark.usefixtures("stubs")
def test_an_ignore_filter_silences_it(pc: Pinecone) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", IncompatibleResourceWarning)
        page = pc.backups.list()

    assert _ours(caught) == []
    assert [e.backup_id for e in page.incompatible] == ["bk-2027"]


@respx.mock
def test_nothing_is_emitted_when_nothing_was_left_out(pc: Pinecone) -> None:
    respx.get(f"{BASE}/backups").mock(
        side_effect=[
            httpx.Response(200, json={"data": []}),
            httpx.Response(200, json={"data": [], "incompatible_data": []}),
            httpx.Response(200, json={"data": [], "incompatible_data": [None, {}]}),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", IncompatibleResourceWarning)
        for _ in range(3):
            pc.backups.list()


@pytest.mark.usefixtures("stubs")
def test_the_warning_points_at_the_callers_line(pc: Pinecone) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        list(pc.indexes.list())

    (warning,) = _ours(caught)
    assert warning.filename == __file__


@pytest.mark.usefixtures("stubs")
async def test_async_lists_warn_once_per_type_and_point_at_the_caller(
    apc: AsyncPinecone,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            [i async for i in apc.indexes.list()]
            await apc.backups.list()
            await apc.backup_schedules.history(schedule_id="sched-1")

    ours = _ours(caught)
    assert [str(w.message) for w in ours] == [
        incompatible_message("indexes"),
        incompatible_message("backups"),
    ]
    assert {w.filename for w in ours} == {__file__}


def test_with_default_filters_a_fresh_process_sees_one_line_per_type() -> None:
    script = textwrap.dedent(
        """
        import json
        from pinecone._internal.adapters.backups_adapter import BackupsAdapter
        from pinecone._internal.adapters.indexes_adapter import IndexesAdapter

        backups = json.dumps(
            {"data": [], "incompatible_data": [{"backup_id": "bk-2027"}]}
        ).encode()
        indexes = json.dumps(
            {"indexes": [], "incompatible_indexes": [{"name": "docs-v2"}]}
        ).encode()
        for _ in range(3):
            BackupsAdapter.to_backup_list(backups)
            IndexesAdapter.to_index_list(indexes)
        print("done")
        """
    )

    run = subprocess.run(  # noqa: S603 — fixed argv, sys.executable is trusted
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60
    )

    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "done"
    lines = [line for line in run.stderr.splitlines() if "IncompatibleResourceWarning" in line]
    assert len(lines) == 2
    assert "Some backups in this project" in lines[0]
    assert "Some indexes in this project" in lines[1]
