"""Every unit test runs in exactly one of two CI jobs.

``Architecture`` runs ``tests/unit/architecture`` and the ``unit-tests`` matrix
runs the rest. Dropping either half would leave tests that no job runs, and
nothing else would notice.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "on-push.yml"
ARCHITECTURE = "tests/unit/architecture"


@pytest.fixture(scope="module")
def jobs() -> dict[str, Any]:
    loaded = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    found = loaded["jobs"]
    assert isinstance(found, dict)
    return found


def _pytest_commands(job: dict[str, Any]) -> list[list[str]]:
    commands = [shlex.split(step["run"]) for step in job["steps"] if "run" in step]
    return [command[command.index("pytest") + 1 :] for command in commands if "pytest" in command]


def test_the_architecture_job_runs_only_the_architecture_tests(jobs: dict[str, Any]) -> None:
    job = jobs["architecture"]
    commands = _pytest_commands(job)
    assert job["name"] == "Architecture"
    assert len(commands) == 2
    for arguments in commands:
        assert [a for a in arguments if not a.startswith("-")] == [ARCHITECTURE]


def test_the_unit_job_runs_every_other_unit_test(jobs: dict[str, Any]) -> None:
    (arguments,) = _pytest_commands(jobs["unit-tests"])
    assert [a for a in arguments if not a.startswith("-")] == ["tests/unit"]
    assert [a for a in arguments if a.startswith("--ignore")] == [f"--ignore={ARCHITECTURE}"]
