"""Every wait computes its sleep with ``poll_sleep_seconds``.

A loop that sleeps a fixed interval runs past its deadline when less time is left. The
check finds each ``time.sleep``, ``asyncio.sleep`` and ``anyio.sleep`` in ``pinecone/``
outside ``_internal`` whose argument is not a call to the helper. A sleep that does not wait
for the server carries a marker::

    time.sleep(delay)  # sdk-lint: allow sleep - <reason>
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import Finding, files_read_for, how_to_mark, without_marked
from tests.unit.architecture._names import calls_to, dotted_names, imported_names, source_files
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce

RULE = RULES["14"]

SLEEPS = frozenset({"anyio.sleep", "asyncio.sleep", "time.sleep"})
HELPER = "pinecone._internal.indexes_helpers.poll_sleep_seconds"


def hand_written_sleeps(root: Path) -> tuple[list[Finding], list[str]]:
    """Sleeps that neither the helper nor a marker accounts for, and problems with markers."""
    findings: list[Finding] = []
    problems: list[str] = []
    read = set(files_read_for("sleep", root))
    for source in source_files(root):
        if root / source.path not in read:
            continue
        names = imported_names(ast.parse(source.text), source.module, source.is_package)
        found = [
            Finding(
                source.path,
                call.lineno,
                f"{owner} calls {name} with a delay it chose itself",
                call.end_lineno or 0,
            )
            for owner, call, name in calls_to(SLEEPS, source)
            if not _uses_the_helper(call, names)
        ]
        remaining, marker_problems = without_marked("sleep", source.path, source.text, found)
        findings += remaining
        problems += marker_problems
    return findings, problems


def _uses_the_helper(call: ast.Call, names: dict[str, set[str]]) -> bool:
    delay = call.args[0] if call.args else None
    return isinstance(delay, ast.Call) and dotted_names(delay.func, names) == {HELPER}


def test_every_wait_uses_the_shared_helper() -> None:
    findings, problems = hand_written_sleeps(REPO_ROOT)
    enforce(RULE, map(str, findings), exemption=how_to_mark("sleep"), stale=problems)


def test_the_scan_reaches_the_waits_that_use_the_helper() -> None:
    paths = {source.path for source in source_files(REPO_ROOT) for _ in calls_to(SLEEPS, source)}
    assert {
        "pinecone/client/indexes.py",
        "pinecone/async_client/indexes.py",
        "pinecone/client/assistants.py",
        "pinecone/async_client/assistants.py",
    } <= paths


def _check(
    tmp_path: Path, source: str, rel: str = "pinecone/client/things.py"
) -> tuple[list[str], list[str]]:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    findings, problems = hand_written_sleeps(tmp_path)
    return [str(finding) for finding in findings], problems


@pytest.mark.parametrize(
    "source",
    [
        "import time\ndef wait():\n    time.sleep(5)\n",
        "import time\ndef wait(delay):\n    time.sleep(min(delay, 5))\n",
        "from time import sleep\ndef wait():\n    sleep(5)\n",
        "import asyncio\nasync def wait():\n    await asyncio.sleep(5)\n",
        "import anyio\nasync def wait():\n    await anyio.sleep(5)\n",
        "def wait():\n    import time as t\n    t.sleep(5)\n",
    ],
)
def test_check_catches_a_hand_written_sleep(tmp_path: Path, source: str) -> None:
    [finding], problems = _check(tmp_path, source)
    assert finding.startswith("pinecone/client/things.py:3  wait calls ")
    assert problems == []


_IMPORTS = "import time\nfrom pinecone._internal.indexes_helpers import poll_sleep_seconds\n"


@pytest.mark.parametrize(
    "source",
    [
        _IMPORTS
        + "def wait(timeout, start):\n    time.sleep(poll_sleep_seconds(5, timeout, start))\n",
        "import time\ndef wait():\n    time.sleep(5)  # sdk-lint: allow sleep - paces calls\n",
        "def wait(self):\n    self.sleep(5)\n",
    ],
)
def test_check_accepts_the_helper_and_a_marked_sleep(tmp_path: Path, source: str) -> None:
    assert _check(tmp_path, source) == ([], [])


def test_the_shared_helpers_may_sleep(tmp_path: Path) -> None:
    source = "import time\ndef wait():\n    time.sleep(5)\n"
    assert _check(tmp_path, source, "pinecone/_internal/helpers.py") == ([], [])


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("time.sleep(5)  # sdk-lint: allow sleep", "has no reason"),
        ("time.time()  # sdk-lint: allow sleep - paces calls", "excuses nothing"),
    ],
)
def test_check_reports_a_bad_marker(tmp_path: Path, line: str, problem: str) -> None:
    findings, problems = _check(tmp_path, f"import time\n{line}\n")
    assert findings == []
    assert len(problems) == 1
    assert problem in problems[0]
