"""Executes the code blocks in ``docs/migration/incompatible-resources.md``.

The blocks run in order in one namespace against a stubbed control plane. A
top-level statement followed by a ``# SomeError: message`` comment must raise
that exception with a message starting with the comment's text. A ``print``
call with a trailing ``# output`` comment must print that, where ``...``
stands for any text.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import re
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import pinecone
from pinecone._internal import incompatible_warning
from pinecone._internal.constants import DEFAULT_BASE_URL
from tests.factories import make_backup_response, make_index_response

GUIDE = Path(__file__).resolve().parents[2] / "docs/migration/incompatible-resources.md"
EXPECTED = re.compile(r"# (\w+(?:Error|Warning)): (.*)")
OUTPUT = re.compile(r"print\(.*\)\s+# (.*)")
BASE = DEFAULT_BASE_URL


def _entry(id_field: str, value: str) -> dict[str, Any]:
    return {
        id_field: value,
        "minimum_api_version": "2027-04",
        "preview_api_version": None,
        "message": f"{value} uses features that API version 2026-10 can't represent.",
    }


INDEXES = {
    "indexes": [make_index_response(name="movies")],
    "incompatible_indexes": [_entry("name", "docs-v2")],
}
BACKUP_PAGES = {
    None: {
        "data": [make_backup_response(backup_id="bk-1")],
        "incompatible_data": [_entry("backup_id", "bk-2027")],
        "pagination": {"next": "page-2"},
    },
    "page-2": {
        "data": [make_backup_response(backup_id="bk-2")],
        "incompatible_data": [_entry("backup_id", "bk-2028")],
    },
}


def _backups(request: httpx.Request) -> httpx.Response:
    token = request.url.params.get("paginationToken")
    return httpx.Response(200, json=BACKUP_PAGES[token])


COLLECTIONS = {"collections": [], "incompatible_collections": [_entry("name", "archive")]}
INCOMPATIBLE_412 = {
    "error": {
        "code": "FAILED_PRECONDITION",
        "message": "Index docs-v2 uses features that API version 2026-10 can't represent.",
    },
    "status": 412,
}


def _blocks() -> list[str]:
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(), re.DOTALL)
    assert blocks, f"no python blocks found in {GUIDE}"
    return blocks


@pytest.fixture
def stubs() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{BASE}/indexes").mock(return_value=httpx.Response(200, json=INDEXES))
        router.get(f"{BASE}/backups").mock(side_effect=_backups)
        router.get(f"{BASE}/collections").mock(return_value=httpx.Response(200, json=COLLECTIONS))
        router.get(f"{BASE}/indexes/docs-v2").mock(
            return_value=httpx.Response(412, json=INCOMPATIBLE_412)
        )
        router.delete(url__regex=rf"{BASE}/backups/[^/]+$").mock(return_value=httpx.Response(202))
        router.delete(url__regex=rf"{BASE}/indexes/[^/]+$").mock(return_value=httpx.Response(202))
        yield router


@pytest.fixture(autouse=True)
def _fresh_filters() -> Iterator[None]:
    incompatible_warning._warned.clear()
    with warnings.catch_warnings():
        yield
    incompatible_warning._warned.clear()


def _expected_error(lines: list[str], stmt: ast.stmt) -> tuple[type[BaseException], str] | None:
    end = stmt.end_lineno or stmt.lineno
    following = lines[end] if end < len(lines) else ""
    match = EXPECTED.fullmatch(following.strip())
    if match is None:
        return None
    name, message = match.groups()
    return getattr(pinecone, name, None) or getattr(builtins, name), message


def _expected_output(lines: list[str], stmt: ast.stmt) -> str | None:
    if stmt.lineno != stmt.end_lineno:
        return None
    match = OUTPUT.fullmatch(lines[stmt.lineno - 1].strip())
    return match.group(1) if match else None


def _run_block(source: str, namespace: dict[str, Any]) -> int:
    lines = source.splitlines()
    checked = 0
    for stmt in ast.parse(source).body:
        code = compile(ast.Module(body=[stmt], type_ignores=[]), str(GUIDE), "exec")
        error = _expected_error(lines, stmt)
        output = _expected_output(lines, stmt)
        if error is not None:
            cls, message = error
            with pytest.raises(cls) as excinfo:
                exec(code, namespace)  # noqa: S102
            assert str(excinfo.value).startswith(message), str(excinfo.value)
            checked += 1
            continue
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            exec(code, namespace)  # noqa: S102
        if output is not None:
            pattern = ".*".join(re.escape(part) for part in output.split("..."))
            assert re.fullmatch(pattern, captured.getvalue().strip()), captured.getvalue()
            checked += 1
    return checked


def _expectation_count(blocks: list[str]) -> int:
    count = 0
    for source in blocks:
        for line in source.splitlines():
            stripped = line.strip()
            if EXPECTED.fullmatch(stripped) or OUTPUT.fullmatch(stripped):
                count += 1
    return count


def test_every_block_runs_in_order_as_the_page_says(stubs: respx.MockRouter) -> None:
    blocks = _blocks()
    namespace: dict[str, Any] = {}

    checked = sum(_run_block(source, namespace) for source in blocks)

    assert checked == _expectation_count(blocks), "an expectation comment was not checked"
    deleted = {call.request.url.path for call in stubs.calls if call.request.method == "DELETE"}
    assert {
        "/backups/bk-1",
        "/backups/bk-2",
        "/backups/bk-2027",
        "/backups/bk-2028",
        "/indexes/movies",
        "/indexes/docs-v2",
    } <= deleted


def test_the_warning_text_on_the_page_is_the_text_the_sdk_emits() -> None:
    page = " ".join(GUIDE.read_text().split())
    shown = incompatible_warning.incompatible_message("indexes")

    assert f"IncompatibleResourceWarning: {shown}" in page
