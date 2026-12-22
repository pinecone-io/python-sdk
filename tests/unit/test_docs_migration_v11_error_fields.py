"""Executes the code blocks in ``docs/migration/v11-error-fields.md``."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

GUIDE = Path(__file__).resolve().parents[2] / "docs/migration/v11-error-fields.md"
CONTROL = "https://api.pinecone.io"
NOT_FOUND = {
    "error": {"code": "NOT_FOUND", "message": "Index 'movie-recommendations' not found."},
    "status": 404,
}
INCOMPATIBLE = {
    "error": {
        "code": "FAILED_PRECONDITION",
        "reason": "RESOURCE_INCOMPATIBLE_WITH_API_VERSION",
        "message": "Index catalog-v2 uses features API version 2026-10 can't represent.",
        "details": {
            "api_version": "2026-10",
            "minimum_api_version": "2027-04",
        },  # sdk-lint: allow api-version-literal - server error detail fixture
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
        router.get(f"{CONTROL}/indexes/movie-recommendations").mock(
            return_value=httpx.Response(404, json=NOT_FOUND)
        )
        router.get(f"{CONTROL}/indexes/catalog-v2").mock(
            return_value=httpx.Response(412, json=INCOMPATIBLE)
        )
        yield router


def test_every_block_runs_in_order(
    stubs: respx.MockRouter, capsys: pytest.CaptureFixture[str]
) -> None:
    namespace: dict[str, Any] = {}
    for source in _blocks():
        exec(compile(source, str(GUIDE), "exec"), namespace)  # noqa: S102
    printed = capsys.readouterr().out.splitlines()
    assert printed == ["Not Found", "None", "Use API version 2027-04 or later"]
    assert stubs.calls.call_count == 3
