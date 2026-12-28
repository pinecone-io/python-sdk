"""Tests for line-check.yml, the check of one commit of a release line.

GitHub is the only thing that can run the whole workflow, so these check what
it may hold, which commit each job reads, and what its shell steps hand on,
run here with a stand-in for ``lines.py``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
TEXT = (WORKFLOWS / "line-check.yml").read_text()
WORKFLOW: dict[Any, Any] = yaml.safe_load(TEXT)
JOBS: dict[str, Any] = WORKFLOW["jobs"]
STEPS = [(job, step) for job, body in JOBS.items() for step in body.get("steps", [])]
PUBLIC_CONTENT: dict[str, Any] = yaml.safe_load((WORKFLOWS / "public-content.yml").read_text())
CALLED = {
    name: yaml.safe_load((WORKFLOWS / name).read_text())
    for name in ("_line-test.yml", "_line-build.yml")
}

needs_shell = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("jq") is None or shutil.which("openssl") is None,
    reason="needs bash, jq and openssl",
)

SHA = "c" * 40
PLAN = {
    "line": "10.x",
    "sha": SHA,
    "version": "10.3.1",
    "start_tag": "v10.3.0",
    "import_check": "import pinecone\nimport pinecone._grpc",
    "refusals": [],
    "warnings": [f"{SHA} is not on release-10.x yet"],
}


def secrets_named(node: Any) -> list[str]:
    """Every secret an expression in the parsed workflow names."""
    if isinstance(node, dict):
        return [
            name
            for key, value in node.items()
            for name in secrets_named(key) + secrets_named(value)
        ]
    if isinstance(node, list):
        return [name for item in node for name in secrets_named(item)]
    if isinstance(node, str):
        return re.findall(r"secrets\.(\w+)", node)
    return []


def step_named(job: str, name: str) -> dict[str, Any]:
    (step,) = [step for step in JOBS[job]["steps"] if step.get("name") == name]
    return dict(step)


def run_step(
    step: dict[str, Any], tmp_path: Path, stand_in: str = "", **env: str
) -> subprocess.CompletedProcess[str]:
    """Run a step's script as GitHub does, with ``python`` replaced by ``stand_in``."""
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    (tools / "python").write_text(f"#!/bin/sh\necho \"$*\" >> '{tmp_path}/calls'\n{stand_in}\n")
    (tools / "python").chmod(0o755)
    files = {name: tmp_path / name for name in ("output", "summary")}
    for path in files.values():
        path.touch()
    base = {
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(files["output"]),
        "GITHUB_STEP_SUMMARY": str(files["summary"]),
    }
    return subprocess.run(  # noqa: S603
        ["bash", "-e", "-c", step["run"]],  # noqa: S607
        cwd=tmp_path,
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def outputs(tmp_path: Path) -> dict[str, str]:
    """Read ``$GITHUB_OUTPUT`` the way GitHub does."""
    lines = iter((tmp_path / "output").read_text().splitlines())
    found = {}
    for line in lines:
        if "<<" in line and "=" not in line.split("<<")[0]:
            name, delimiter = line.split("<<", 1)
            body = []
            for entry in lines:
                if entry == delimiter:
                    break
                body.append(entry)
            found[name] = "\n".join(body)
        else:
            name, _, value = line.partition("=")
            found[name] = value
    return found


def holds(condition: str, context: dict[str, Any]) -> bool:
    """Evaluate a job's ``if`` over ``context``, for the operators this workflow uses."""

    def value(match: re.Match[str]) -> str:
        found: Any = context
        for key in match[0].split("."):
            found = found.get(key) if isinstance(found, dict) else None
        return repr(found)

    text = condition.removeprefix("${{").removesuffix("}}")
    text = re.sub(r"\b(?:github|needs)(?:\.\w+)+", value, text)
    text = text.replace("!cancelled()", "True").replace("always()", "True")
    text = text.replace("&&", " and ").replace("||", " or ")
    return bool(eval(" ".join(text.split()), {"__builtins__": {}}))  # noqa: S307


def pull_request(head: str | None, *, base: str, private: bool) -> dict[str, Any]:
    return {
        "github": {
            "event_name": "pull_request_target",
            "repository": base,
            "event": {
                "repository": {"private": private},
                "pull_request": {"head": {"repo": {"full_name": head} if head else None}},
            },
        },
        "needs": {"plan": {"outputs": {"changed": "3"}}},
    }


def test_pull_requests_to_a_line_branch_and_dispatches_run_it() -> None:
    assert set(WORKFLOW[True]) == {"pull_request_target", "workflow_dispatch"}
    assert WORKFLOW[True]["pull_request_target"] == {
        "types": ["opened", "reopened", "synchronize"],
        "branches": ["release-*"],
    }
    inputs = WORKFLOW[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"line", "ref"}
    assert inputs["line"]["type"] == "choice"
    assert inputs["ref"]["required"] is False


@pytest.mark.parametrize("job", [job for job in JOBS if job != "result"])
def test_only_a_private_repositorys_own_branches_run_a_job(job: str) -> None:
    condition = JOBS[job]["if"]
    assert holds(condition, pull_request("org/sdk", base="org/sdk", private=True))
    for refused in [
        pull_request("someone/sdk", base="org/sdk", private=True),
        pull_request("someone/sdk", base="org/sdk", private=False),
        pull_request("org/sdk", base="org/sdk", private=False),
        pull_request(None, base="org/sdk", private=True),
    ]:
        assert not holds(condition, refused)


@pytest.mark.parametrize("head", ["org/sdk", "someone/sdk", None], ids=["own", "fork", "deleted"])
def test_the_result_reports_on_every_pull_request_of_a_private_repository(
    head: str | None,
) -> None:
    condition = JOBS["result"]["if"]
    assert holds(condition, pull_request(head, base="org/sdk", private=True))
    assert not holds(condition, pull_request(head, base="org/sdk", private=False))


@pytest.mark.parametrize("job", JOBS)
def test_a_dispatch_runs_every_job(job: str) -> None:
    dispatch = {
        "github": {"event_name": "workflow_dispatch", "event": {"repository": {"private": True}}},
        "needs": {"plan": {"outputs": {"changed": "3"}}},
    }
    assert holds(JOBS[job]["if"], dispatch)


def test_only_a_newer_run_for_the_same_pull_request_cancels_one() -> None:
    assert WORKFLOW["concurrency"] == {
        "group": (
            "line-check-${{ github.event_name }}-"
            "${{ github.event.pull_request.number || github.run_id }}"
        ),
        "cancel-in-progress": True,
    }


def test_no_job_can_reach_a_cache() -> None:
    assert WORKFLOW["cache-mode"] == "none"
    for workflow in (WORKFLOW, *CALLED.values()):
        for name, job in workflow["jobs"].items():
            assert "cache-mode" not in job, name
            for step in job.get("steps", []):
                uses, options = step.get("uses", ""), step.get("with", {})
                assert "cache" not in uses, name
                assert not options.get("cache"), name
                assert not options.get("sccache"), name
                if "setup-uv@" in uses:
                    assert options["enable-cache"] is False, name


def test_plan_and_scan_run_nothing_from_the_commit() -> None:
    plan = JOBS["plan"]["steps"]
    assert "ref" not in plan[0]["with"]
    assert [step["uses"].split("@")[0] for step in plan if "uses" in step] == [
        "actions/checkout",
        "actions/setup-python",
    ]
    assert [step["uses"].split("@")[0] for step in JOBS["scan"]["steps"]] == [
        "actions/checkout",
        "pinecone-io/sdk-styleguide/actions/public-scan",
    ]


def test_it_can_read_and_nothing_more() -> None:
    assert WORKFLOW["permissions"] == {"contents": "read"}
    for name, job in JOBS.items():
        assert "permissions" not in job, name
        assert "environment" not in job, name


def test_the_api_key_is_its_only_secret_and_goes_only_to_the_tests() -> None:
    assert sorted(set(secrets_named(WORKFLOW))) == ["PINECONE_API_KEY"]
    assert JOBS["test"]["secrets"] == {"PINECONE_API_KEY": "${{ secrets.PINECONE_API_KEY }}"}
    assert [name for name, job in JOBS.items() if "secrets" in json.dumps(job)] == ["test"]


def test_no_checkout_keeps_a_token() -> None:
    checkouts = [step for _job, step in STEPS if "actions/checkout" in step.get("uses", "")]
    assert len(checkouts) == 2
    assert all(step["with"]["persist-credentials"] is False for step in checkouts)


def test_expressions_never_reach_a_script() -> None:
    assert [step["name"] for _job, step in STEPS if "${{" in step.get("run", "")] == []


def test_actions_are_pinned_to_a_commit() -> None:
    used = [step["uses"] for _job, step in STEPS if "uses" in step]
    assert [uses for uses in used if not re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", uses)] == []


def test_the_plan_reads_the_whole_history() -> None:
    assert JOBS["plan"]["steps"][0]["with"]["fetch-depth"] == 0


def test_every_job_reads_the_planned_commit() -> None:
    sha = "${{ needs.plan.outputs.sha }}"
    plan = "${{ needs.plan.outputs.plan }}"
    assert JOBS["test"]["uses"] == "./.github/workflows/_line-test.yml"
    assert JOBS["test"]["with"] == {"sha": sha, "plan": plan}
    assert JOBS["build"]["uses"] == "./.github/workflows/_line-build.yml"
    assert JOBS["build"]["with"] == {
        "sha": sha,
        "version": "${{ needs.plan.outputs.version }}",
        "plan": plan,
    }
    checkout = JOBS["scan"]["steps"][0]
    assert checkout["with"]["ref"] == sha
    assert checkout["with"]["fetch-depth"] == 0


def test_the_scan_is_the_one_main_runs_scoped_to_the_changed_files() -> None:
    (theirs,) = [
        step for step in PUBLIC_CONTENT["jobs"]["scan"]["steps"] if "public-scan" in step["uses"]
    ]
    (ours,) = [step for step in JOBS["scan"]["steps"] if "public-scan" in step.get("uses", "")]
    assert ours["uses"] == theirs["uses"]
    assert ours["with"] == {
        **theirs["with"],
        "exclude-paths": "${{ needs.plan.outputs.exclude }}",
    }


def test_the_scan_runs_after_a_refused_plan_but_not_with_nothing_to_read() -> None:
    condition = JOBS["scan"]["if"]
    assert condition.startswith("!cancelled() && ")
    context = pull_request("org/sdk", base="org/sdk", private=True)
    for changed, runs in [("3", True), ("0", False), ("", False)]:
        context["needs"]["plan"]["outputs"]["changed"] = changed
        assert holds(condition, context) is runs


def test_every_step_reads_the_same_line_and_the_pull_requests_exact_head() -> None:
    for name in ("Plan the check", "Summarize"):
        assert step_named("plan", name)["env"] == {
            "LINE": "${{ steps.line.outputs.line }}",
            "REF": "${{ inputs.ref || github.event.pull_request.head.sha }}",
        }


@needs_shell
@pytest.mark.parametrize(
    ("chosen", "base", "line"),
    [("", "release-10.x", "10.x"), ("", "release-9.x", "9.x"), ("11.x", "", "11.x")],
    ids=["pull-request", "unregistered", "dispatch"],
)
def test_the_line_comes_from_the_base_branch_or_the_input(
    tmp_path: Path, chosen: str, base: str, line: str
) -> None:
    step = step_named("plan", "Work out the line")
    assert step["env"] == {"INPUT": "${{ inputs.line }}", "BASE": "${{ github.base_ref }}"}
    assert run_step(step, tmp_path, INPUT=chosen, BASE=base).returncode == 0
    assert outputs(tmp_path) == {"line": line}


@needs_shell
def test_an_unregistered_line_fails_and_is_named(tmp_path: Path) -> None:
    pytest.importorskip("tomllib", reason="lines.py needs Python 3.11 or newer")
    real_lines_py = f'script=$1; shift; exec "{sys.executable}" "{REPO_ROOT}/$script" "$@"'
    step = step_named("plan", "Plan the check")
    result = run_step(step, tmp_path, real_lines_py, LINE="6.x", REF=SHA)
    assert result.returncode == 1
    assert "::error::no line '6.x' in the registry" in result.stderr
    assert outputs(tmp_path) == {}


PASSED = {"PLAN": "success", "SCAN": "success", "TEST": "success", "BUILD": "success"}


def test_the_result_waits_for_every_job_even_after_a_cancel() -> None:
    job = JOBS["result"]
    assert job["name"] == "Line check"
    assert set(job["needs"]) == set(JOBS) - {"result"}
    assert job["if"].startswith("always() && ")
    assert job["steps"][0]["env"] == {
        **{name.upper(): f"${{{{ needs.{name}.result }}}}" for name in job["needs"]},
        "CHANGED": "${{ needs.plan.outputs.changed }}",
    }


@needs_shell
@pytest.mark.parametrize(
    ("env", "code"),
    [
        ({"CHANGED": "3"}, 0),
        ({"CHANGED": "0", "SCAN": "skipped"}, 0),
        ({"CHANGED": "", "SCAN": "skipped"}, 1),
        ({"CHANGED": "3", "SCAN": "failure"}, 1),
        ({"CHANGED": "3", "TEST": "failure"}, 1),
        ({"CHANGED": "3", "BUILD": "cancelled"}, 1),
        ({"CHANGED": "3", "PLAN": "failure", "TEST": "skipped", "BUILD": "skipped"}, 1),
        ({"CHANGED": "", **dict.fromkeys(["PLAN", "SCAN", "TEST", "BUILD"], "skipped")}, 1),
    ],
    ids=["all", "nothing-to-scan", "no-scope", "scan", "test", "cancelled", "refused", "fork"],
)
def test_the_result_passes_only_when_every_job_did(
    tmp_path: Path, env: dict[str, str], code: int
) -> None:
    step = step_named("result", "Require every job to pass")
    assert run_step(step, tmp_path, **{**PASSED, **env}).returncode == code


@needs_shell
@pytest.mark.parametrize("status", [0, 1], ids=["accepted", "refused"])
def test_plan_hands_on_the_commit_and_keeps_its_exit_status(tmp_path: Path, status: int) -> None:
    (tmp_path / "canned.json").write_text(json.dumps(PLAN, indent=2))
    result = run_step(
        step_named("plan", "Plan the check"),
        tmp_path,
        f"cat '{tmp_path}/canned.json'\nexit {status}",
        LINE="10.x",
        REF="backport",
    )
    assert result.returncode == status
    assert (tmp_path / "calls").read_text() == (
        "scripts/release/lines.py plan --check-only --line 10.x --ref backport\n"
    )
    found = outputs(tmp_path)
    assert json.loads(found.pop("plan")) == PLAN
    assert found == {"sha": SHA, "version": "10.3.1", "start_tag": "v10.3.0"}


@needs_shell
def test_plan_that_reads_no_commit_hands_on_nothing(tmp_path: Path) -> None:
    result = run_step(
        step_named("plan", "Plan the check"), tmp_path, "exit 1", LINE="10.x", REF="nowhere"
    )
    assert result.returncode == 1
    assert outputs(tmp_path) == {}


@needs_shell
def test_scope_hands_on_every_exclusion_and_the_changed_count(tmp_path: Path) -> None:
    exclude = ["README.md", "docs/a\\[b\\].md", "x" * 300]
    scope = {"sha": SHA, "since": "v10.3.0", "changed": ["Cargo.lock"], "exclude": exclude}
    (tmp_path / "canned.json").write_text(json.dumps(scope))
    step = step_named("plan", "Find the files changed since the line started")
    result = run_step(step, tmp_path, f"cat '{tmp_path}/canned.json'", SHA=SHA, SINCE="v10.3.0")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "calls").read_text() == (
        f"scripts/release/lines.py scan-scope --ref {SHA} --since v10.3.0\n"
    )
    assert outputs(tmp_path) == {"changed": "1", "exclude": "\n".join(exclude)}


@needs_shell
def test_scope_fails_when_lines_py_does(tmp_path: Path) -> None:
    step = step_named("plan", "Find the files changed since the line started")
    assert run_step(step, tmp_path, "exit 1", SHA=SHA, SINCE="").returncode != 0


@needs_shell
def test_summary_says_a_pull_request_head_is_not_on_the_branch_yet(tmp_path: Path) -> None:
    (tmp_path / "plan.json").write_text(json.dumps(PLAN))
    scope = {"since": "v10.3.0", "changed": ["Cargo.lock", "README.md"], "exclude": []}
    (tmp_path / "scope.json").write_text(json.dumps(scope))
    result = run_step(step_named("plan", "Summarize"), tmp_path, LINE="10.x", REF="backport")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "summary").read_text() == (
        "## Line 10.x at backport\n\n"
        f"Commit `{SHA}`, version 10.3.1.\n\n"
        f"- Warning: {SHA} is not on release-10.x yet\n\n"
        "The public-content scan reads the 2 files changed since v10.3.0.\n"
    )


@needs_shell
def test_summary_says_when_there_is_nothing_to_scan(tmp_path: Path) -> None:
    refused = {**PLAN, "refusals": ["the version files disagree"], "warnings": []}
    (tmp_path / "plan.json").write_text(json.dumps(refused))
    (tmp_path / "scope.json").write_text(json.dumps({"since": "v10.3.0", "changed": []}))
    result = run_step(step_named("plan", "Summarize"), tmp_path, LINE="10.x", REF="")
    assert result.returncode == 0, result.stderr
    summary = (tmp_path / "summary").read_text()
    assert summary.startswith("## Line 10.x at the tip of its branch\n")
    assert "- Refused: the version files disagree\n" in summary
    assert summary.endswith(
        "Every file at this commit is as it was at v10.3.0, "
        "so the public-content scan has nothing to read.\n"
    )


@needs_shell
def test_summary_of_a_commit_that_only_deletes_files_says_nothing_is_new(tmp_path: Path) -> None:
    pytest.importorskip("tomllib", reason="lines.py needs Python 3.11 or newer")
    origin = tmp_path / "origin"
    origin.mkdir()
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(origin), *args],  # noqa: S607
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    (origin / "kept.txt").write_text("kept\n")
    (origin / "gone.txt").write_text("gone\n")
    git("add", ".")
    git("commit", "-q", "-m", "start")
    git("tag", "v1.0.0")
    git("rm", "-q", "gone.txt")
    git("commit", "-q", "-m", "delete")
    sha = git("rev-parse", "HEAD")
    real_lines_py = (
        f'script=$1; shift; exec "{sys.executable}" "{REPO_ROOT}/$script" "$@" --repo "{origin}"'
    )

    scope = step_named("plan", "Find the files changed since the line started")
    result = run_step(
        scope, tmp_path, real_lines_py, SHA=sha, SINCE="v1.0.0", GIT_CONFIG_NOSYSTEM="1"
    )
    assert result.returncode == 0, result.stderr
    assert outputs(tmp_path) == {"changed": "0", "exclude": "kept.txt"}

    (tmp_path / "plan.json").write_text(json.dumps({**PLAN, "sha": sha, "warnings": []}))
    result = run_step(step_named("plan", "Summarize"), tmp_path, LINE="10.x", REF="")
    assert result.returncode == 0, result.stderr
    summary = (tmp_path / "summary").read_text()
    assert summary.endswith(
        "Every file at this commit is as it was at v1.0.0, "
        "so the public-content scan has nothing to read.\n"
    )


@needs_shell
def test_summary_of_a_plan_that_read_no_commit(tmp_path: Path) -> None:
    result = run_step(step_named("plan", "Summarize"), tmp_path, LINE="10.x", REF="nowhere")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "summary").read_text() == (
        "## Line 10.x at nowhere\n\n"
        "The plan couldn't read the commit. The Plan job's log has the error.\n"
    )
