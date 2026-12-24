"""Tests for scripts/release/manifest.py, the record each release keeps of itself."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "release" / "manifest.py"

_spec = importlib.util.spec_from_file_location("release_manifest_for_tests", SCRIPT)
assert _spec is not None and _spec.loader is not None
manifest: Any = importlib.util.module_from_spec(_spec)
sys.modules["release_manifest_for_tests"] = manifest
_spec.loader.exec_module(manifest)

SHA = "a" * 40
WORKFLOW_SHA = "b" * 40
REGISTRY_BLOB = "c" * 40
RUN_ENV = {
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_REPOSITORY": "pinecone-io/python-sdk",
    "GITHUB_RUN_ID": "123",
    "GITHUB_RUN_ATTEMPT": "2",
    "GITHUB_SHA": WORKFLOW_SHA,
}
WHEELS = ["x86_64-unknown-linux-gnu", "aarch64-apple-darwin"]


def plan(**changes: Any) -> dict[str, Any]:
    base = {
        "line": "10.x",
        "branch": "release-10.x",
        "sha": SHA,
        "version": "10.3.1",
        "previous_tag": "v10.3.0",
        "python": ["3.10", "3.12"],
        "suites": [{"name": "unit", "setup": "s", "run": "r"}],
        "integration": {"setup": "s", "run": "r", "secrets": ["PINECONE_API_KEY"]},
        "recipe": {"sdist": True, "wheels": [{"target": target} for target in WHEELS]},
        "required_runs": {},
        "latest": False,
        "docs": "none",
        "notes_header": "Maintenance release.",
        "refusals": [],
    }
    return {**base, **changes}


def junit(path: Path, tests: int = 5, failures: int = 0, errors: int = 0, skipped: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests">'
        f'<testsuite name="pytest" tests="{tests}" failures="{failures}" errors="{errors}" '
        f'skipped="{skipped}"></testsuite></testsuites>'
    )


class Run:
    """The files a release run leaves for the manifest job."""

    def __init__(self, root: Path, run_plan: dict[str, Any]) -> None:
        self.root, self.plan = root, run_plan
        self.dist, self.tools, self.junit = root / "dist", root / "tools", root / "junit"
        self.sums = root / "sums" / "SHA256SUMS"
        for path in (self.dist, self.tools, self.junit, self.sums.parent):
            path.mkdir(parents=True, exist_ok=True)
        for name in ("pinecone-10.3.1-cp310-abi3-linux.whl", "pinecone-10.3.1.tar.gz"):
            (self.dist / name).write_bytes(name.encode())
        self.sums.write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                for p in sorted(self.dist.iterdir())
            )
        )
        jobs = [f"wheel {target}" for target in WHEELS] + ["sdist"]
        for job in jobs:
            record = {"job": job, "line": "10.x", "tools": {"rustc": "rustc 1.98.0 (x)"}}
            directory = self.tools / f"tools-{job.replace(' ', '-')}"
            directory.mkdir()
            (directory / "tools.json").write_text(json.dumps(record))
        for python in run_plan["python"]:
            junit(self.junit / f"10.x-unit-py{python}.xml")
        junit(self.junit / "10.x-integration-py3.12.xml", tests=40, skipped=2)

    def args(self, *flags: str) -> list[str]:
        return [
            "write",
            "--dist",
            str(self.dist),
            "--sums",
            str(self.sums),
            "--tools",
            str(self.tools),
            "--junit",
            str(self.junit),
            "--registry-blob",
            REGISTRY_BLOB,
            "--out",
            str(self.root / "release-manifest.json"),
            *flags,
        ]

    def write(
        self, monkeypatch: pytest.MonkeyPatch, *flags: str
    ) -> tuple[int, dict[str, Any] | None]:
        monkeypatch.setenv("PLAN", json.dumps(self.plan))
        code = manifest.main(self.args(*flags))
        out = self.root / "release-manifest.json"
        return code, json.loads(out.read_text()) if out.is_file() else None


@pytest.fixture(autouse=True)
def run_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in RUN_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RESULTS", raising=False)


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path, plan())


def test_writes_every_field(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    code, written = run.write(monkeypatch)
    assert code == 0
    assert written is not None
    assert {k: written[k] for k in ("schema", "line", "version", "sha", "previous_tag")} == {
        "schema": 1,
        "line": "10.x",
        "version": "10.3.1",
        "sha": SHA,
        "previous_tag": "v10.3.0",
    }
    assert written["dry_run"] is False
    assert written["definition"] == {
        "workflow": ".github/workflows/release-prod.yaml",
        "workflow_sha": WORKFLOW_SHA,
        "registry": ".github/release-lines.toml",
        "registry_blob": REGISTRY_BLOB,
    }
    assert written["run"] == {
        "repository": "pinecone-io/python-sdk",
        "id": "123",
        "attempt": "2",
        "url": "https://github.com/pinecone-io/python-sdk/actions/runs/123/attempts/2",
    }
    assert written["release"] == {"latest": False, "docs": "none"}
    assert written["tests"]["suites"] == [
        {
            "name": "unit",
            "python": p,
            "tests": 5,
            "passed": 4,
            "failed": 0,
            "errors": 0,
            "skipped": 1,
        }
        for p in ("3.10", "3.12")
    ]
    assert written["tests"]["integration"] == {
        "python": "3.12",
        "tests": 40,
        "passed": 38,
        "failed": 0,
        "errors": 0,
        "skipped": 2,
    }
    assert [record["job"] for record in written["tools"]] == [
        "sdist",
        "wheel aarch64-apple-darwin",
        "wheel x86_64-unknown-linux-gnu",
    ]
    assert [(f["name"], f["sha256"]) for f in written["files"]] == [
        (p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(run.dist.iterdir())
    ]


def test_records_the_runs_a_line_requires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://github.com/pinecone-io/python-sdk/actions/runs/9"
    run = Run(tmp_path, plan(required_runs={"testing-pr.yaml": url}, integration=None))
    code, written = run.write(monkeypatch)
    assert code == 0
    assert written is not None
    assert written["tests"]["required_runs"] == {"testing-pr.yaml": url}
    assert written["tests"]["integration"] is None


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda r: (r.junit / "10.x-unit-py3.12.xml").unlink(), "no JUnit report for unit"),
        (lambda r: junit(r.junit / "10.x-unit-py3.10.xml", failures=1), "1 failures and 0 errors"),
        (lambda r: junit(r.junit / "10.x-unit-py3.10.xml", errors=2), "0 failures and 2 errors"),
        (lambda r: junit(r.junit / "10.x-unit-py3.10.xml", tests=3, skipped=3), "passed no tests"),
        (lambda r: (r.junit / "10.x-integration-py3.12.xml").unlink(), "one integration report"),
        (lambda r: (r.junit / "10.x-unit-py3.10.xml").write_text("<oops"), "can't read"),
        (lambda r: (r.dist / "extra.whl").write_bytes(b"x"), "differ from the digests"),
        (
            lambda r: (r.dist / "pinecone-10.3.1.tar.gz").write_bytes(b"changed"),
            "differ from the digests",
        ),
        (
            lambda r: (r.tools / "tools-sdist" / "tools.json").unlink(),
            "no tool record from the sdist job",
        ),
    ],
    ids=[
        "missing-report",
        "failure",
        "error",
        "all-skipped",
        "no-integration",
        "unreadable",
        "extra-file",
        "changed-file",
        "missing-tools",
    ],
)
def test_refuses_a_run_that_did_not_gate(
    run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damage: Any,
    problem: str,
) -> None:
    damage(run)
    code, written = run.write(monkeypatch)
    assert code == 1
    assert written is None
    assert problem in capsys.readouterr().err


def test_skipped_tests_only_in_a_dry_run(
    run: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for path in run.junit.iterdir():
        path.unlink()
    code, written = run.write(monkeypatch, "--tests-skipped")
    assert code == 1
    assert "tests can be skipped only in a dry run" in capsys.readouterr().err

    code, written = run.write(monkeypatch, "--tests-skipped", "--dry-run")
    assert code == 0
    assert written is not None
    assert written["dry_run"] is True
    assert written["tests"] == {
        "skipped": True,
        "suites": [],
        "integration": None,
        "required_runs": {},
    }


def written_manifest(run: Run, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    code, written = run.write(monkeypatch)
    assert code == 0
    assert written is not None
    return written


def test_tag_message_carries_the_key_fields(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    message = manifest.tag_message(written_manifest(run, monkeypatch))
    assert message.splitlines()[0] == "Release 10.3.1 of line 10.x"
    for expected in [
        f"commit: {SHA}",
        f"workflow: {WORKFLOW_SHA} .github/workflows/release-prod.yaml",
        f"registry: {REGISTRY_BLOB} .github/release-lines.toml",
        "run: https://github.com/pinecone-io/python-sdk/actions/runs/123/attempts/2",
        "tests: unit py3.10: 4 passed, 0 failed, 0 errors, 1 skipped",
        "tests: integration py3.12: 38 passed, 0 failed, 0 errors, 2 skipped",
        "release-manifest.json",
    ]:
        assert expected in message
    for path in run.dist.iterdir():
        assert f"sha256: {hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" in message


def summary(
    run_plan: dict[str, Any] | None,
    written: dict[str, Any] | None,
    results: dict[str, str],
    *,
    dry_run: bool,
    tests_skipped: bool = False,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    monkeypatch.setenv("RESULTS", json.dumps({job: {"result": r} for job, r in results.items()}))
    args = argparse.Namespace(dry_run=dry_run, tests_skipped=tests_skipped)
    text: str = manifest.summary(run_plan, written, args)
    return text


ALL_PASSED = dict.fromkeys(manifest.JOBS, "success")
DRY_RUN_PASSED = {
    **ALL_PASSED,
    "publish": "skipped",
    "tag": "skipped",
    "github-release": "skipped",
    "publish-docs": "skipped",
}
RUNBOOK_LINK = "https://github.com/pinecone-io/python-sdk/blob/main/RELEASING.md"


def test_summary_after_a_dry_run_gives_the_real_run_command(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = summary(
        run.plan,
        written_manifest(run, monkeypatch),
        DRY_RUN_PASSED,
        dry_run=True,
        monkeypatch=monkeypatch,
    )
    assert (
        "gh workflow run release-prod.yaml -R pinecone-io/python-sdk --ref main "
        f"-f line=10.x -f ref={SHA} -f dryRun=false"
    ) in text
    assert "METADATA" in text
    assert "| unit | 3.10 | 4 | 0 | 0 | 1 |" in text
    assert "| integration | 3.12 | 38 | 0 | 0 | 2 |" in text
    assert "| Latest on GitHub | no |" in text
    assert "| Docs | none |" in text
    assert "pinecone-10.3.1.tar.gz" in text
    assert RUNBOOK_LINK in text
    assert "gh release edit" not in text


def test_summary_after_a_dry_run_that_skipped_tests_offers_no_release(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = {**DRY_RUN_PASSED, "test": "skipped"}
    text = summary(
        run.plan, None, results, dry_run=True, tests_skipped=True, monkeypatch=monkeypatch
    )
    assert "gh workflow run" not in text
    assert "Tests were skipped" in text


def test_summary_after_a_real_run_of_an_old_line(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    text = summary(
        run.plan,
        written_manifest(run, monkeypatch),
        {**ALL_PASSED, "publish-docs": "skipped"},
        dry_run=False,
        monkeypatch=monkeypatch,
    )
    assert "gh release edit v10.3.1 -R pinecone-io/python-sdk --draft=false --latest=false" in text
    assert "scripts/sync_from_public.sh release-10.x --push" in text
    assert "gh workflow run" not in text
    assert RUNBOOK_LINK in text


def test_summary_of_the_current_line_sets_latest_and_names_the_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = plan(line="11.x", branch="main", version="11.2.0", latest=True, docs="prod")
    text = summary(current, None, ALL_PASSED, dry_run=False, monkeypatch=monkeypatch)
    assert "gh release edit v11.2.0 -R pinecone-io/python-sdk --draft=false --latest=true" in text
    assert "scripts/sync_from_public.sh main --push" in text
    assert "| Docs | sdk.pinecone.io/python/ |" in text


RERUN = "gh run rerun 123 -R pinecone-io/python-sdk --failed"
AFTER_PUBLISH_SKIPPED = {"tag": "skipped", "github-release": "skipped", "publish-docs": "skipped"}


@pytest.mark.parametrize(
    ("docs", "changes", "unfinished", "has_draft"),
    [
        (
            "none",
            {**AFTER_PUBLISH_SKIPPED, "tag": "failure"},
            "tag (failure), github-release (skipped)",
            False,
        ),
        (
            "prod",
            {**AFTER_PUBLISH_SKIPPED, "tag": "cancelled"},
            "tag (cancelled), github-release (skipped), publish-docs (skipped)",
            False,
        ),
        (
            "none",
            {"github-release": "failure", "publish-docs": "skipped"},
            "github-release (failure)",
            False,
        ),
        ("prod", {"github-release": "cancelled"}, "github-release (cancelled)", False),
        ("prod", {"publish-docs": "failure"}, "publish-docs (failure)", True),
        ("prod", {"publish-docs": "cancelled"}, "publish-docs (cancelled)", True),
        ("prod", {"publish-docs": "skipped"}, "publish-docs (skipped)", True),
    ],
)
def test_summary_names_every_job_left_unfinished_after_publishing(
    monkeypatch: pytest.MonkeyPatch,
    docs: str,
    changes: dict[str, str],
    unfinished: str,
    has_draft: bool,
) -> None:
    results = {**ALL_PASSED, **changes}
    text = summary(plan(docs=docs), None, results, dry_run=False, monkeypatch=monkeypatch)
    assert f"10.3.1 is on PyPI, but these jobs did not finish: {unfinished}.**" in text
    assert RERUN in text
    assert ("gh release edit" in text) is has_draft


@pytest.mark.parametrize(
    ("docs", "docs_result"), [("none", "skipped"), ("prod", "success")], ids=["none", "prod"]
)
def test_summary_of_a_finished_release_names_nothing_unfinished(
    monkeypatch: pytest.MonkeyPatch, docs: str, docs_result: str
) -> None:
    results = {**ALL_PASSED, "publish-docs": docs_result}
    text = summary(plan(docs=docs), None, results, dry_run=False, monkeypatch=monkeypatch)
    assert "did not finish" not in text
    assert "gh run rerun" not in text
    assert "gh release edit" in text


@pytest.mark.parametrize("result", ["failure", "cancelled"])
def test_summary_when_publish_may_have_uploaded_some_files(
    monkeypatch: pytest.MonkeyPatch, result: str
) -> None:
    results = {**ALL_PASSED, "publish": result, **AFTER_PUBLISH_SKIPPED}
    text = summary(plan(), None, results, dry_run=False, monkeypatch=monkeypatch)
    assert "some files may already be on PyPI" in text
    assert "https://pypi.org/project/pinecone/10.3.1/" in text
    assert RERUN in text
    assert "Nothing was published" not in text
    assert "gh release edit" not in text


def test_summary_when_nothing_was_published(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    results = {
        **ALL_PASSED,
        "manifest": "failure",
        "publish": "skipped",
        **AFTER_PUBLISH_SKIPPED,
    }
    text = summary(run.plan, None, results, dry_run=False, monkeypatch=monkeypatch)
    assert "Nothing was published" in text
    assert "gh run rerun" not in text
    assert "gh release edit" not in text


def test_summary_lists_the_plan_refusals(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    refused = plan(refusals=["10.3.1 is already on PyPI"])
    text = summary(refused, None, {"plan": "failure"}, dry_run=True, monkeypatch=monkeypatch)
    assert "### Refused\n\n- 10.3.1 is already on PyPI" in text


def test_summary_without_a_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    text = summary(None, None, {"plan": "failure"}, dry_run=False, monkeypatch=monkeypatch)
    assert "refused before a plan" in text
    assert "| plan | failure |" in text
    assert RUNBOOK_LINK in text


def test_summary_command_reads_an_absent_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PLAN", "")
    code = manifest.main(["summary", "--manifest", str(tmp_path / "none.json")])
    assert code == 0
    assert "refused before a plan" in capsys.readouterr().out


def test_tag_message_command_needs_a_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert manifest.main(["tag-message", "--manifest", str(tmp_path / "none.json")]) == 1
    assert "no manifest" in capsys.readouterr().err
