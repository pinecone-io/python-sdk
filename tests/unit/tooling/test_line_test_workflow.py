"""Tests for _line-test.yml, the workflow that tests one commit of a release line.

GitHub is the only thing that can run the whole workflow, so these check the
parts that decide whether its result means anything: which commit it checks out,
which plan fields it reads, and what its shell steps do, run here with the
environment the workflow gives them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
import yaml

tomllib: Any = pytest.importorskip("tomllib", reason="lines.py needs Python 3.11 or newer")

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "_line-test.yml"
SCRIPT = REPO_ROOT / "scripts" / "release" / "lines.py"

_spec = importlib.util.spec_from_file_location("release_lines_for_tests", SCRIPT)
assert _spec is not None and _spec.loader is not None
lines: Any = importlib.util.module_from_spec(_spec)
sys.modules["release_lines_for_tests"] = lines
_spec.loader.exec_module(lines)

REGISTRY: dict[str, Any] = lines.load_registry(lines.REGISTRY)
TEXT = WORKFLOW.read_text()
JOBS: dict[str, Any] = yaml.safe_load(TEXT)["jobs"]
STEPS = [(job, step) for job, body in JOBS.items() for step in body["steps"]]

needs_shell = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("jq") is None, reason="needs bash and jq"
)


def step_named(job: str, name: str) -> dict[str, Any]:
    (step,) = [step for step in JOBS[job]["steps"] if step.get("name") == name]
    return dict(step)


def run_step(step: dict[str, Any], cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run a step's script the way GitHub does by default, with ``env`` as its variables."""
    base = {"PATH": os.environ["PATH"], "HOME": str(cwd), "RUNNER_TEMP": str(cwd)}
    return subprocess.run(  # noqa: S603
        ["bash", "-e", "-c", step["run"]],  # noqa: S607
        cwd=cwd,
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_every_checkout_is_the_commit_under_test() -> None:
    checkouts = [step for _job, step in STEPS if "actions/checkout" in step.get("uses", "")]
    assert len(checkouts) == len(JOBS)
    for step in checkouts:
        assert step["with"] == {"ref": "${{ inputs.sha }}", "persist-credentials": False}


def test_expressions_never_reach_a_script() -> None:
    assert [step["name"] for _job, step in STEPS if "${{" in step.get("run", "")] == []


def test_actions_are_pinned_to_a_commit() -> None:
    used = [step["uses"] for _job, step in STEPS if "uses" in step]
    assert [uses for uses in used if not re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", uses)] == []


def pure_python_registry() -> dict[str, Any]:
    """A line that compiles nothing and has no live tests."""
    line = {k: v for k, v in REGISTRY["lines"]["10.x"].items() if k not in ("rust", "integration")}
    line["recipe"] = "pure-python"
    line["checks"] = {k: v for k, v in line["checks"].items() if k != "rust"}
    return {**REGISTRY, "lines": {"10.x": line}}


@pytest.mark.parametrize(
    ("registry", "line"),
    [*((REGISTRY, line) for line in REGISTRY["lines"]), (pure_python_registry(), "10.x")],
    ids=[*REGISTRY["lines"], "pure-python"],
)
def test_every_plan_field_the_workflow_reads_exists(registry: dict[str, Any], line: str) -> None:
    plan = lines.line_settings(registry, line)
    paths = set(re.findall(r"fromJSON\(inputs\.plan\)\.([\w.]+)", TEXT))
    assert "checks.setup" in paths
    for path in paths:
        value = plan
        for key in path.split("."):
            if value is None:
                break
            assert key in value, path
            value = value[key]


def test_every_python_runs_every_suite() -> None:
    job = JOBS["suites"]
    assert job["strategy"]["matrix"] == {
        "python": "${{ fromJSON(inputs.plan).python }}",
        "suite": "${{ fromJSON(inputs.plan).suites }}",
    }
    assert job["strategy"]["fail-fast"] is False
    assert job["env"]["UV_PYTHON"] == "${{ matrix.python }}"
    assert job["name"] == (
        "${{ fromJSON(inputs.plan).line }} ${{ matrix.suite.name }} py${{ matrix.python }}"
    )


def test_only_the_integration_steps_see_the_secrets() -> None:
    declared = set(yaml.safe_load(TEXT)[True]["workflow_call"]["secrets"])
    holders = {
        (job, step["name"]): {name for name in step["env"] if name in declared}
        for job, step in STEPS
        if "secrets." in json.dumps(step)
    }
    assert holders == {
        ("integration", "Require every secret the tests need"): declared,
        ("integration", "Run the suite"): declared,
    }
    assert "secrets." not in json.dumps([body.get("env", {}) for body in JOBS.values()])


@needs_shell
@pytest.mark.parametrize(
    ("env", "code"),
    [({}, 1), ({"PINECONE_API_KEY": ""}, 1), ({"PINECONE_API_KEY": "key"}, 0)],
    ids=["unset", "empty", "set"],
)
def test_an_empty_secret_fails_before_anything_else(
    tmp_path: Path, env: dict[str, str], code: int
) -> None:
    step = JOBS["integration"]["steps"][0]
    result = run_step(step, tmp_path, NAMES='["PINECONE_API_KEY"]', **env)
    assert result.returncode == code
    assert ("::error::the secret PINECONE_API_KEY is empty" in result.stdout) is (code == 1)


@needs_shell
def test_an_unreadable_list_of_secrets_fails(tmp_path: Path) -> None:
    step = JOBS["integration"]["steps"][0]
    for names in ("null", "[]", ""):
        assert run_step(step, tmp_path, NAMES=names, PINECONE_API_KEY="key").returncode != 0


@needs_shell
@pytest.mark.parametrize(
    ("job", "name"), [("checks", "Run every check"), ("rust", "Run every Rust check")]
)
def test_every_check_runs_even_after_one_fails(tmp_path: Path, job: str, name: str) -> None:
    step = step_named(job, name)
    commands = ["cat; echo one >> log", "false | true", 'printf "%s\\n" "t w o" >> log', "exit 0"]
    result = run_step(step, tmp_path, COMMANDS=json.dumps(commands))
    assert result.returncode == 1
    assert (tmp_path / "log").read_text() == "one\nt w o\n"
    assert "::error::failed: false | true" in result.stdout
    assert result.stdout.count("::error::") == 1

    passing = [command for command in commands if command != "false | true"]
    assert run_step(step, tmp_path, COMMANDS=json.dumps(passing)).returncode == 0


@needs_shell
@pytest.mark.parametrize(
    "commands", ["null", "[]", "", "{"], ids=["null", "none", "empty", "invalid"]
)
def test_unreadable_checks_fail_instead_of_passing(tmp_path: Path, commands: str) -> None:
    result = run_step(step_named("checks", "Run every check"), tmp_path, COMMANDS=commands)
    assert result.returncode != 0


@needs_shell
@pytest.mark.parametrize("job", ["suites", "integration"])
def test_a_suite_leaves_a_report_with_its_counts(tmp_path: Path, job: str) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_x.py").write_text(
        "import pytest\n"
        "def test_pass(): pass\n"
        "def test_fail(): assert False\n"
        "def test_skip(): pytest.skip('no')\n"
    )
    command = f'"{sys.executable}" -m pytest -q test_x.py'
    result = run_step(
        step_named(job, "Run the suite"), tmp_path, COMMAND=command, JUNIT_NAME="10.x-unit-py3.12"
    )
    assert result.returncode == 1
    report = ElementTree.parse(tmp_path / "junit" / "10.x-unit-py3.12.xml")  # noqa: S314
    suite = report.getroot().find("testsuite")
    assert suite is not None
    counts = {key: suite.get(key) for key in ("tests", "failures", "errors", "skipped")}
    assert counts == {"tests": "3", "failures": "1", "errors": "0", "skipped": "1"}

    upload = step_named(job, "Upload the JUnit report")
    assert upload["with"]["path"].endswith("/junit/${{ env.JUNIT_NAME }}.xml")
    assert upload["with"]["if-no-files-found"] == "error"


CI_JOBS = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "on-push.yml").read_text())["jobs"]


@pytest.mark.parametrize(
    ("command", "job"),
    [
        ("ruff check", "lint"),
        ("ruff format --check", "lint"),
        ("mypy --strict pinecone/ tests/", "typecheck"),
        ("pytest tests/unit", "unit-tests"),
        ("cargo fmt --all --check", "rust"),
        ("cargo clippy --all-targets -- -D warnings", "rust"),
        ("cargo check --all-targets", "rust"),
        ("cargo audit --file ../Cargo.lock", "rust"),
        ("cargo test --no-default-features", "rust"),
        ('make -C docs html SPHINXOPTS="-W"', "docs"),
    ],
)
def test_the_current_line_runs_what_ci_runs(command: str, job: str) -> None:
    (current,) = [line for line in REGISTRY["lines"].values() if line["status"] == "current"]
    ours = [suite["run"] for suite in current["suites"]]
    ours += current["checks"]["run"] + current["checks"]["rust"]
    assert any(command in step.get("run", "") for step in CI_JOBS[job]["steps"])
    assert any(command in run for run in ours)


def test_the_current_line_runs_on_the_pythons_ci_uses() -> None:
    (current,) = [line for line in REGISTRY["lines"].values() if line["status"] == "current"]
    matrix = CI_JOBS["unit-tests"]["strategy"]["matrix"]
    assert current["python"] == matrix["python-version"]
