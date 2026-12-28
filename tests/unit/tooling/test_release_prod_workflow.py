"""Tests for release-prod.yaml, the workflow that releases one commit of one line.

GitHub is the only thing that can run the whole workflow. These check what
decides whether a release can go wrong: what the plan job refuses, which jobs a
dry run skips, what the publish job keeps, and what the tag and release steps do,
run here with the environment the workflow gives them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-prod.yaml"
TEXT = WORKFLOW.read_text()
DOCUMENT: dict[Any, Any] = yaml.safe_load(TEXT)
JOBS: dict[str, Any] = DOCUMENT["jobs"]
STEPS = [(job, step) for job, body in JOBS.items() for step in body.get("steps", [])]
SHA = "a" * 40

needs_shell = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("bash", "jq", "git")),
    reason="needs bash, jq and git",
)


def step_named(job: str, name: str) -> dict[str, Any]:
    (step,) = [step for step in JOBS[job]["steps"] if step.get("name") == name]
    return dict(step)


def run_step(
    step: dict[str, Any], cwd: Path, path: str | None = None, **env: str
) -> subprocess.CompletedProcess[str]:
    """Run a step's script the way GitHub runs a bash step, with ``env`` as its variables."""
    base = {
        "PATH": path or os.environ["PATH"],
        "HOME": str(cwd),
        "RUNNER_TEMP": str(cwd),
        "GITHUB_OUTPUT": str(cwd / "output"),
    }
    return subprocess.run(  # noqa: S603
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],  # noqa: S607
        cwd=cwd,
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def outputs(cwd: Path) -> dict[str, str]:
    lines = (cwd / "output").read_text().splitlines() if (cwd / "output").exists() else []
    return dict(line.split("=", 1) for line in lines)


def evaluate(expression: str, names: dict[str, Any], *, ok: bool, cancelled: bool) -> Any:
    """The value of a GitHub expression, for the operators and functions this workflow uses."""
    body = expression.strip().removeprefix("${{").removesuffix("}}")
    python = re.sub(
        r"\b(?:needs|inputs)(?:\.[\w-]+)+", lambda found: f"names[{found.group()!r}]", body
    )
    python = python.replace("&&", " and ").replace("||", " or ")
    python = re.sub(r"!(?!=)", " not ", python)
    functions = {
        "always": lambda: True,
        "cancelled": lambda: cancelled,
        "failure": lambda: not ok and not cancelled,
        "success": lambda: ok and not cancelled,
        "format": lambda template, *values: template.format(*values),
    }
    return eval(  # noqa: S307
        " ".join(python.split()), {"__builtins__": {}}, {**functions, "names": names}
    )


def simulate(
    *,
    dry_run: bool = False,
    skip_tests: bool = False,
    docs: str = "none",
    outcomes: dict[str, str] | None = None,
) -> dict[str, str]:
    """Each job's result when the jobs that run end as ``outcomes`` says, or succeed."""
    names: dict[str, Any] = {
        "inputs.dryRun": dry_run,
        "inputs.skipTests": skip_tests,
        "needs.plan.outputs.docs": docs,
    }
    results: dict[str, str] = {}
    ancestors: dict[str, set[str]] = {}
    for name, body in JOBS.items():
        needs = body.get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        ancestors[name] = set(needs).union(*(ancestors[need] for need in needs))
        ok = all(results[job] == "success" for job in ancestors[name])
        cancelled = "cancelled" in results.values()
        condition = body.get("if", "success()")
        # GitHub adds success() to a condition that calls no status function.
        if not re.search(r"\b(always|cancelled|failure|success)\(\)", condition):
            condition = f"success() && ({condition.strip().removeprefix('${{').removesuffix('}}')})"
        visible = {**names, **{f"needs.{job}.result": results[job] for job in needs}}
        runs = evaluate(condition, visible, ok=ok, cancelled=cancelled)
        results[name] = (outcomes or {}).get(name, "success") if runs else "skipped"
    return results


def test_inputs() -> None:
    inputs = DOCUMENT[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"line", "ref", "dryRun", "skipTests"}
    assert inputs["line"]["type"] == "choice"
    assert inputs["ref"]["required"] is False
    assert inputs["dryRun"]["default"] is True
    assert inputs["skipTests"]["default"] is False


def test_runs_are_queued_per_line() -> None:
    assert DOCUMENT["concurrency"] == {
        "group": "release-prod-${{ inputs.line }}",
        "cancel-in-progress": False,
    }


@pytest.mark.parametrize(
    ("dry_run", "ref", "name"),
    [
        (True, "", "Release 10.x (dry run)"),
        (True, SHA, f"Release 10.x (dry run) at {SHA}"),
        (False, SHA, f"Release 10.x at {SHA}"),
    ],
)
def test_a_run_is_named_for_what_it_releases(dry_run: bool, ref: str, name: str) -> None:
    names = {"inputs.line": "10.x", "inputs.dryRun": dry_run, "inputs.ref": ref}
    rendered = re.sub(
        r"\$\{\{.*?\}\}",
        lambda found: str(evaluate(found.group(), names, ok=True, cancelled=False)),
        DOCUMENT["run-name"],
    )
    assert rendered == name


def test_expressions_never_reach_a_script() -> None:
    assert [step["name"] for _job, step in STEPS if "${{" in step.get("run", "")] == []


def test_actions_are_pinned_to_a_commit() -> None:
    used = [step["uses"] for _job, step in STEPS if "uses" in step]
    used += [body["uses"] for body in JOBS.values() if "uses" in body]
    unpinned = [u for u in used if not u.startswith("./")]
    assert [u for u in unpinned if not re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u)] == []


def test_every_job_waits_for_the_plan() -> None:
    for name, body in JOBS.items():
        if name != "plan":
            needs = body["needs"]
            assert "plan" in ([needs] if isinstance(needs, str) else needs), name


def test_tests_and_build_are_the_line_workflows() -> None:
    assert JOBS["test"]["uses"] == "./.github/workflows/_line-test.yml"
    assert JOBS["test"]["secrets"] == {"PINECONE_API_KEY": "${{ secrets.PINECONE_API_KEY }}"}
    assert JOBS["build"]["uses"] == "./.github/workflows/_line-build.yml"
    for job in ("test", "build"):
        assert JOBS[job]["with"]["sha"] == "${{ needs.plan.outputs.sha }}"
        assert JOBS[job]["with"]["plan"] == "${{ needs.plan.outputs.plan }}"


GATES = {"plan", "test", "build", "manifest"}
RELEASED = {*GATES, "publish", "tag", "github-release"}


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        ({}, RELEASED),
        ({"docs": "prod"}, {*RELEASED, "publish-docs"}),
        ({"dry_run": True, "docs": "prod"}, GATES),
        ({"dry_run": True, "skip_tests": True}, GATES - {"test"}),
        ({"skip_tests": True}, {"plan", "build"}),
        ({"outcomes": {"plan": "failure"}}, {"plan"}),
        ({"outcomes": {"test": "failure"}}, {"plan", "test", "build"}),
        ({"outcomes": {"test": "failure"}, "dry_run": True}, {"plan", "test", "build"}),
        ({"outcomes": {"build": "failure"}}, {"plan", "test", "build"}),
        ({"outcomes": {"build": "cancelled"}}, {"plan", "test", "build"}),
        ({"outcomes": {"manifest": "failure"}}, GATES),
        ({"outcomes": {"publish": "failure"}, "docs": "prod"}, {*GATES, "publish"}),
        ({"outcomes": {"tag": "failure"}, "docs": "prod"}, {*GATES, "publish", "tag"}),
        (
            {"outcomes": {"github-release": "failure"}, "docs": "prod"},
            {*RELEASED, "publish-docs"},
        ),
    ],
    ids=[
        "real-old-line",
        "real-current-line",
        "dry-run",
        "dry-run-without-tests",
        "real-without-tests",
        "plan-refused",
        "tests-failed",
        "dry-run-tests-failed",
        "build-failed",
        "build-cancelled",
        "manifest-failed",
        "publish-failed",
        "tag-failed",
        "draft-failed",
    ],
)
def test_which_jobs_run(run: dict[str, Any], expected: set[str]) -> None:
    ran = {job for job, result in simulate(**run).items() if result != "skipped"}
    assert ran == {*expected, "summary"}


def test_publish_keeps_its_trust() -> None:
    job = JOBS["publish"]
    assert job["environment"]["name"] == "pypi-prod"
    assert job["permissions"] == {"id-token": "write", "attestations": "write"}
    (upload,) = [s for s in job["steps"] if "pypa/gh-action-pypi-publish" in s.get("uses", "")]
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish@dc37677b")
    assert upload["with"] == {"packages-dir": "dist", "attestations": True}
    oidc = [
        name for name, body in JOBS.items() if "id-token" in json.dumps(body.get("permissions"))
    ]
    assert oidc == ["publish"]


def test_only_tag_and_release_jobs_can_write() -> None:
    writers = {
        name for name, body in JOBS.items() if "write" in body.get("permissions", {}).values()
    }
    assert writers == {"publish", "tag", "github-release"}
    assert DOCUMENT["permissions"] == {"contents": "read"}


def test_docs_are_built_from_the_released_commit() -> None:
    job = JOBS["publish-docs"]
    assert job["with"] == {"ref": "${{ needs.plan.outputs.sha }}", "channel": "prod"}
    assert job["secrets"] == {"SSH_DEPLOY_KEY": "${{ secrets.SSH_DEPLOY_KEY }}"}


def test_the_summary_waits_for_every_job() -> None:
    assert set(JOBS["summary"]["needs"]) == set(JOBS) - {"summary"}


@needs_shell
@pytest.mark.parametrize(
    ("ref", "dry_run", "skip_tests", "error"),
    [
        ("refs/heads/main", "true", "false", None),
        ("refs/heads/main", "false", "false", None),
        ("refs/heads/main", "true", "true", None),
        ("refs/heads/release-10.x", "true", "false", "runs only from main"),
        ("refs/tags/v10.3.1", "false", "false", "runs only from main"),
        ("refs/heads/main", "false", "true", "skipTests is allowed only with dryRun"),
    ],
)
def test_plan_refuses_a_dispatch_it_cannot_release(
    tmp_path: Path, ref: str, dry_run: str, skip_tests: str, error: str | None
) -> None:
    step = JOBS["plan"]["steps"][0]
    result = run_step(step, tmp_path, GITHUB_REF=ref, DRY_RUN=dry_run, SKIP_TESTS=skip_tests)
    assert result.returncode == (1 if error else 0)
    if error:
        assert error in result.stdout


def stub_lines(cwd: Path, code: int, document: dict[str, Any] | None) -> Path:
    """A lines.py that records its arguments and prints ``document``."""
    script = cwd / "scripts" / "release" / "lines.py"
    script.parent.mkdir(parents=True)
    printed = json.dumps(document) if document is not None else ""
    script.write_text(
        "import json, sys\n"
        f"open({str(cwd / 'argv')!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        f"sys.stdout.write({printed!r})\n"
        f"sys.exit({code})\n"
    )
    return cwd / "argv"


PLAN = {"line": "10.x", "sha": SHA, "version": "10.3.1", "docs": "none", "refusals": []}


@needs_shell
@pytest.mark.parametrize(
    ("ref", "dry_run", "argv"),
    [
        ("", "true", ["plan", "--line", "10.x"]),
        (SHA, "true", ["plan", "--line", "10.x", "--ref", SHA]),
        ("", "false", ["plan", "--line", "10.x", "--publish"]),
        (SHA, "false", ["plan", "--line", "10.x", "--ref", SHA, "--publish"]),
    ],
)
def test_plan_publishes_only_on_a_real_run(
    tmp_path: Path, ref: str, dry_run: str, argv: list[str]
) -> None:
    recorded = stub_lines(tmp_path, 0, PLAN)
    step = step_named("plan", "Plan the release")
    result = run_step(step, tmp_path, LINE="10.x", REF=ref, DRY_RUN=dry_run)
    assert result.returncode == 0, result.stderr
    assert json.loads(recorded.read_text()) == argv
    assert outputs(tmp_path) == {
        "plan": json.dumps(PLAN, separators=(",", ":")),
        "sha": SHA,
        "version": "10.3.1",
        "docs": "none",
    }


@needs_shell
def test_plan_keeps_a_refused_plan_and_fails(tmp_path: Path) -> None:
    refused = {**PLAN, "version": None, "refusals": ["the version files disagree"]}
    stub_lines(tmp_path, 1, refused)
    result = run_step(step_named("plan", "Plan the release"), tmp_path, LINE="10.x", REF="")
    assert result.returncode == 1
    assert outputs(tmp_path)["version"] == ""
    assert json.loads(outputs(tmp_path)["plan"])["refusals"] == ["the version files disagree"]


@needs_shell
def test_plan_fails_when_lines_py_prints_nothing(tmp_path: Path) -> None:
    stub_lines(tmp_path, 1, None)
    result = run_step(step_named("plan", "Plan the release"), tmp_path, LINE="10.x", REF="")
    assert result.returncode == 1
    assert outputs(tmp_path) == {}


def fake_gh(tmp_path: Path) -> tuple[str, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > {tmp_path / "gh-args"}\n')
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    return f"{bin_dir}{os.pathsep}{os.environ['PATH']}", tmp_path / "gh-args"


@needs_shell
@pytest.mark.parametrize(
    ("latest", "header"),
    [(False, "Maintenance release of the 10.x line."), (True, "")],
    ids=["old-line", "current-line"],
)
def test_release_is_a_draft_with_latest_and_notes_from_the_plan(
    tmp_path: Path, latest: bool, header: str
) -> None:
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "pinecone-10.3.1.tar.gz").write_text("")
    (tmp_path / "manifest").mkdir()
    (tmp_path / "manifest" / "release-manifest.json").write_text("{}")
    path, recorded = fake_gh(tmp_path)
    plan = {
        "version": "10.3.1",
        "previous_tag": "v10.3.0",
        "latest": latest,
        "notes_header": header,
    }
    step = step_named("github-release", "Create the draft release")
    result = run_step(
        step, tmp_path, path, PLAN=json.dumps(plan), GITHUB_REPOSITORY="pinecone-io/python-sdk"
    )
    assert result.returncode == 0, result.stderr
    expected = [
        "release",
        "create",
        "v10.3.1",
        "-R",
        "pinecone-io/python-sdk",
        "--title",
        "10.3.1",
        "--draft",
        "--verify-tag",
        "--generate-notes",
        "--notes-start-tag",
        "v10.3.0",
        f"--latest={'true' if latest else 'false'}",
        *(["--notes", header] if header else []),
        "dist/pinecone-10.3.1.tar.gz",
        "manifest/release-manifest.json",
    ]
    assert recorded.read_text().splitlines() == expected


@needs_shell
@pytest.mark.parametrize(
    "missing", [{"previous_tag": None}, {"latest": None}, {"latest": "no"}, {"version": None}]
)
def test_release_refuses_an_incomplete_plan(tmp_path: Path, missing: dict[str, Any]) -> None:
    path, recorded = fake_gh(tmp_path)
    plan = {"version": "10.3.1", "previous_tag": "v10.3.0", "latest": False, "notes_header": ""}
    step = step_named("github-release", "Create the draft release")
    result = run_step(
        step, tmp_path, path, PLAN=json.dumps({**plan, **missing}), GITHUB_REPOSITORY="o/r"
    )
    assert result.returncode != 0
    assert not recorded.exists()


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    ).stdout.strip()


@needs_shell
def test_tag_marks_the_tested_commit_and_moves_no_branch(tmp_path: Path) -> None:
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q", "-b", "main")
    git(
        seed,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "main",
    )
    git(seed, "checkout", "-q", "-b", "release-10.x")
    git(
        seed,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "10.3.1",
    )
    line_sha = git(seed, "rev-parse", "HEAD")
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(origin))
    git(tmp_path, "clone", "-q", "--branch", "main", str(origin), str(work))
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    branches_before = git(origin, "for-each-ref", "refs/heads")

    shutil.copytree(REPO_ROOT / "scripts" / "release", work / "scripts" / "release")
    (work / "manifest").mkdir()
    manifest = {
        "version": "10.3.1",
        "line": "10.x",
        "sha": line_sha,
        "definition": {
            "workflow_sha": "b" * 40,
            "workflow": "w",
            "registry_blob": "c",
            "registry": "r",
        },
        "run": {"url": "https://example.invalid/run"},
        "tests": {"suites": [], "integration": None, "required_runs": {}},
        "files": [{"name": "pinecone-10.3.1.tar.gz", "sha256": "d" * 64}],
    }
    (work / "manifest" / "release-manifest.json").write_text(json.dumps(manifest))
    step = step_named("tag", "Tag the commit and push the tag")
    result = run_step(
        step,
        work,
        SHA=line_sha,
        TAG="v10.3.1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
    )
    assert result.returncode == 0, result.stderr

    assert git(origin, "rev-parse", "v10.3.1^{commit}") == line_sha
    assert git(origin, "cat-file", "-t", "v10.3.1") == "tag"
    message = git(origin, "tag", "-l", "--format=%(contents)", "v10.3.1")
    assert message.startswith("Release 10.3.1 of line 10.x")
    assert f"commit: {line_sha}" in message
    assert f"sha256: {'d' * 64}  pinecone-10.3.1.tar.gz" in message
    assert git(origin, "for-each-ref", "refs/heads") == branches_before
