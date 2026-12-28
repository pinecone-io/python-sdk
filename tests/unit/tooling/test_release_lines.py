"""Tests for scripts/release/lines.py, the release-line registry and its guards.

Each ``plan`` refusal runs against a throwaway repository with one line branch per
SDK line, and asserts the whole list of refusals, so a guard that stops working, or
starts refusing something else, fails its own test. ``uv`` and ``cargo`` are stand-ins
that fail when the lock at the commit says ``stale``.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

tomllib: Any = pytest.importorskip("tomllib", reason="lines.py needs Python 3.11 or newer")

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "release" / "lines.py"

_spec = importlib.util.spec_from_file_location("release_lines", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod: Any = importlib.util.module_from_spec(_spec)
sys.modules["release_lines"] = mod
_spec.loader.exec_module(mod)

Registry = dict[str, Any]
Plan = dict[str, Any]

PYTHONS = ["3.12", "3.13"]
MAINTAINED = {
    "status": "maintained",
    "python": PYTHONS,
    "forbid": ["orjson"],
    "latest": False,
    "docs": "none",
    "notes_header": "Maintenance release.",
    "import_check": "import pinecone",
    "suites": [{"name": "unit", "setup": "uv sync", "run": "pytest"}],
    "checks": {"setup": "uv sync", "run": ["ruff check"]},
}
MATURIN = {
    "recipe": "maturin-abi3",
    "rust": "1.98.0",
    "version_files": ["pyproject.toml", "rust/Cargo.toml", "pinecone/__init__.py", "docs/conf.py"],
}
REGISTRY: Registry = {
    "schema": 1,
    "recipes": tomllib.loads((REPO_ROOT / ".github" / "release-lines.toml").read_text())["recipes"],
    "lines": {
        "11.x": {
            **MAINTAINED,
            **MATURIN,
            "branch": "main",
            "status": "current",
            "latest": True,
            "docs": "prod",
        },
        "10.x": {
            **MAINTAINED,
            **MATURIN,
            "branch": "release-10.x",
            "integration": {"setup": "s", "run": "r", "secrets": ["PINECONE_API_KEY"]},
        },
        "8.x": {
            **MAINTAINED,
            "branch": "release-8.x",
            "recipe": "pure-python",
            "version_files": ["pyproject.toml", "pinecone/__version__"],
        },
        "7.x": {**MAINTAINED, **MATURIN, "branch": "release-7.x", "status": "retired"},
    },
}


def fresh_registry() -> Registry:
    """A copy whose lines share no tables, unlike the literal above."""
    registry: Registry = json.loads(json.dumps(REGISTRY))
    return registry


def git(repo: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def write_tree(repo: Path, version: str, pythons: list[str] = PYTHONS) -> None:
    classifiers = [f"Programming Language :: Python :: {python}" for python in pythons]
    pyproject = (
        '[build-system]\nrequires = ["x"]\n\n'
        f'[project]\nname = "pinecone"\nversion = "{version}"\n'
        f"classifiers = {json.dumps(classifiers)}\n"
    )
    files = {"pyproject.toml": pyproject, "uv.lock": "fresh\n"}
    if version.startswith("8."):
        files["pinecone/__version__"] = version
    else:
        files["pinecone/__init__.py"] = f'__version__ = "{version}"\n'
        files["docs/conf.py"] = f'project = "x"\nrelease = "{version}"\n'
        files["rust/Cargo.toml"] = f'[package]\nname = "x"\nversion = "{version}"\n'
        files["Cargo.lock"] = "fresh\n"
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)


class Release:
    """A repository of release lines, cloned from the origin its tags and branches live in."""

    def __init__(self, root: Path) -> None:
        self.origin = root / "origin"
        self.clone = root / "clone"
        self.registry = fresh_registry()
        self.registry_path = root / "release-lines.json"
        self.published = ["8.1.2", "8.2.0rc2", "10.3.0", "11.1.0"]
        self.runs: list[dict[str, str]] = []

    def build(self) -> None:
        self.origin.mkdir()
        git(self.origin, "init", "-q", "-b", "main")
        self.commit("8.1.2", tag="v8.1.2")
        git(self.origin, "branch", "release-8.x")
        self.commit("10.3.0", tag="v10.3.0")
        git(self.origin, "branch", "release-10.x")
        self.commit("11.1.0", tag="v11.1.0")
        for branch, version in {"release-8.x": "8.1.3", "release-10.x": "10.3.1"}.items():
            git(self.origin, "switch", "-q", branch)
            self.commit(version)
        git(self.origin, "switch", "-q", "main")
        self.commit("11.1.1")
        git(self.origin, "clone", "-q", str(self.origin), str(self.clone))

    def commit(self, version: str, tag: str | None = None, **tree: Any) -> str:
        write_tree(self.origin, version, **tree)
        return self.commit_files(f"release {version}", tag=tag)

    def commit_files(self, message: str, tag: str | None = None, **files: str) -> str:
        for name, text in files.items():
            (self.origin / name).write_text(text)
        git(self.origin, "add", "-A")
        git(self.origin, "commit", "-q", "--allow-empty", "-m", message)
        if tag:
            git(self.origin, "tag", tag)
        return git(self.origin, "rev-parse", "HEAD")

    def on(self, branch: str, change: Callable[[], str]) -> str:
        """Make a commit on ``branch`` of the origin and fetch it."""
        git(self.origin, "switch", "-q", branch)
        sha = change()
        git(self.origin, "switch", "-q", "main")
        git(self.clone, "fetch", "-q", "--tags", "origin")
        return sha

    def tip(self, branch: str) -> str:
        return git(self.origin, "rev-parse", branch)

    def fetch_json(self, url: str, headers: dict[str, str]) -> Any:
        if "pypi.org" in url:
            return {"versions": self.published}
        assert f"head_sha={self.tip('release-8.x')}" in url
        return {"workflow_runs": self.runs}

    def plan(self, line: str, ref: str | None = None, **mode: bool) -> Plan:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(mod, "load_registry", lambda _path: self.registry)
            patch.setattr(mod, "fetch_json", self.fetch_json)
            plan: Plan = mod.make_plan(self.registry_path, line, ref, repo=self.clone, **mode)
        return plan


def isolate_git(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GITHUB_SHA", "GITHUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The starting repositories, built once and copied for each test."""
    root = tmp_path_factory.mktemp("release-template")
    with pytest.MonkeyPatch.context() as patch:
        isolate_git(patch)
        Release(root).build()
    return root


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, template: Path) -> Release:
    isolate_git(monkeypatch)
    tools = tmp_path / "bin"
    tools.mkdir()
    stand_ins = {
        "uv": 'for tree; do :; done\nlock="$tree/uv.lock"',
        "cargo": 'for manifest; do :; done\nlock="$(dirname "$manifest")/../Cargo.lock"',
    }
    for name, find_lock in stand_ins.items():
        script = f"""#!/bin/sh
echo "{name} $*" >> "{tmp_path}/calls"
{find_lock}
if grep -q stale "$lock"; then echo "{name}: the lock is stale" >&2; exit 1; fi
"""
        (tools / name).write_text(script)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(tools), prepend=":")
    copied = Release(tmp_path)
    shutil.copytree(template / "origin", copied.origin)
    shutil.copytree(template / "clone", copied.clone)
    git(copied.clone, "remote", "set-url", "origin", str(copied.origin))
    return copied


def test_accepts_a_releasable_commit(release: Release) -> None:
    plan = release.plan("10.x")

    assert plan["refusals"] == []
    assert plan["warnings"] == []
    assert plan["sha"] == release.tip("release-10.x")
    assert plan["version"] == "10.3.1"
    assert plan["previous_tag"] == "v10.3.0"
    assert plan["start_tag"] == "v10.3.0"
    assert plan["recipe"]["name"] == "maturin-abi3"
    install_checks = {w["target"]: w["install_check"] for w in plan["recipe"]["wheels"]}
    assert len(install_checks) == 7
    assert [target for target, on in install_checks.items() if not on] == ["x86_64-apple-darwin"]
    assert plan["latest"] is False


def test_accepts_a_full_sha_for_a_publishing_run(release: Release) -> None:
    sha = release.tip("release-10.x")
    assert release.plan("10.x", sha, publish=True)["refusals"] == []


def test_unknown_line(release: Release) -> None:
    with pytest.raises(mod.LinesError, match=r"no line '6\.x' in the registry"):
        release.plan("6.x")


def test_retired_line(release: Release) -> None:
    with pytest.raises(mod.LinesError, match=r"line 7\.x is retired"):
        release.plan("7.x")


def test_ref_that_names_nothing(release: Release) -> None:
    with pytest.raises(mod.LinesError, match="'nowhere' names no commit"):
        release.plan("10.x", "nowhere")


def test_shallow_clone(release: Release, tmp_path: Path) -> None:
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth=1", f"file://{release.origin}", str(shallow))
    release.clone = shallow
    with pytest.raises(mod.LinesError, match="this clone is shallow"):
        release.plan("11.x")


def test_commit_that_is_not_on_the_line_branch(release: Release) -> None:
    git(release.origin, "branch", "topic", "release-10.x")
    sha = release.on("topic", lambda: release.commit_files("not merged"))
    assert release.plan("10.x", sha)["refusals"] == [f"{sha} is not on release-10.x"]


def test_line_branch_that_does_not_exist(release: Release) -> None:
    sha = release.tip("release-10.x")
    release.registry["lines"]["10.x"]["branch"] = "release-10.y"
    assert release.plan("10.x", sha)["refusals"] == ["origin has no branch release-10.y"]


@pytest.mark.parametrize("ref", [None, "release-10.x", "short"], ids=["none", "branch", "short"])
def test_publishing_an_old_line_needs_a_full_sha(release: Release, ref: str | None) -> None:
    if ref == "short":
        ref = release.tip("release-10.x")[:12]
    refusals = release.plan("10.x", ref, publish=True)["refusals"]
    assert refusals == [
        f"a run that publishes needs --ref as a full 40-character commit SHA, not {ref!r}"
    ]


@pytest.mark.parametrize("publish", [False, True], ids=["dry", "publish"])
def test_current_line_is_released_from_the_workflow_commit(
    release: Release, monkeypatch: pytest.MonkeyPatch, publish: bool
) -> None:
    workflow_commit = release.tip("main")
    monkeypatch.setenv("GITHUB_SHA", workflow_commit)
    later = release.on("main", lambda: release.commit_files("merged during the run"))

    plan = release.plan("11.x", publish=publish)
    assert (plan["sha"], plan["refusals"]) == (workflow_commit, [])

    plan = release.plan("11.x", later, publish=publish)
    assert plan["sha"] == workflow_commit
    assert plan["refusals"] == [
        f"{later} is {later}, but the current line is released from the commit "
        f"the workflow runs on, {workflow_commit}"
    ]


def test_workflow_commit_does_not_stand_in_for_an_old_line(
    release: Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_SHA", release.tip("main"))
    assert release.plan("10.x")["sha"] == release.tip("release-10.x")


def test_version_files_that_disagree(release: Release) -> None:
    release.on(
        "release-10.x",
        lambda: release.commit_files("bump", **{"docs/conf.py": 'release = "10.3.2"\n'}),
    )
    assert release.plan("10.x")["refusals"] == [
        "the version files disagree: pyproject.toml has 10.3.1, rust/Cargo.toml has 10.3.1, "
        "pinecone/__init__.py has 10.3.1, docs/conf.py has 10.3.2"
    ]


def test_version_file_that_is_missing(release: Release) -> None:
    release.registry["lines"]["10.x"]["version_files"] = ["pyproject.toml", "gone.py"]
    assert release.plan("10.x")["refusals"] == [
        "the version files disagree: pyproject.toml has 10.3.1, gone.py has none"
    ]


def test_version_of_another_major(release: Release) -> None:
    release.on("release-10.x", lambda: release.commit("12.0.0"))
    (refusal,) = release.plan("10.x")["refusals"]
    assert refusal.startswith(
        "version 12.0.0 doesn't belong to line 10.x: pyproject.toml has 12.0.0"
    )


@pytest.mark.parametrize("version", ["10.4.0rc1", "10.4", "v10.4.0"])
def test_version_that_is_not_final(release: Release, version: str) -> None:
    release.on("release-10.x", lambda: release.commit(version))
    assert release.plan("10.x")["refusals"] == [f"{version} is not a final version (X.Y.Z)"]


def test_version_below_the_highest_final_tag(release: Release) -> None:
    git(release.origin, "tag", "v10.4.0", "main")
    git(release.clone, "fetch", "-q", "--tags")
    assert release.plan("10.x")["refusals"] == [
        "10.3.1 is not above 10.4.0, the line's highest final tag"
    ]


def test_version_already_tagged(release: Release) -> None:
    git(release.origin, "tag", "v10.3.1", "main")
    git(release.clone, "fetch", "-q", "--tags")
    assert release.plan("10.x")["refusals"] == ["v10.3.1 is already tagged"]


def test_version_tagged_on_the_remote_only(release: Release) -> None:
    git(release.origin, "tag", "v10.3.1", "main")
    assert "v10.3.1" not in git(release.clone, "tag")
    assert release.plan("10.x")["refusals"] == ["v10.3.1 is already tagged"]


def test_version_below_a_final_tag_on_the_remote_only(release: Release) -> None:
    git(release.origin, "tag", "-a", "v10.4.0", "-m", "release", "main")
    assert release.plan("10.x")["refusals"] == [
        "10.3.1 is not above 10.4.0, the line's highest final tag"
    ]


def test_version_already_on_pypi(release: Release) -> None:
    release.published.append("10.3.1")
    assert release.plan("10.x")["refusals"] == ["10.3.1 is already on PyPI"]


def test_version_below_the_highest_on_pypi(release: Release) -> None:
    release.published.append("10.4.0")
    assert release.plan("10.x")["refusals"] == [
        "10.3.1 is not above 10.4.0, the line's highest version on PyPI"
    ]


def test_commit_without_a_final_tag_behind_it(release: Release) -> None:
    for tag in git(release.clone, "tag").splitlines():
        git(release.clone, "tag", "-d", tag)
    assert release.plan("10.x")["refusals"] == [
        "no final release tag is an ancestor of this commit"
    ]


@pytest.mark.parametrize("tag", ["v8.2.0rc2", "v8.1.0.rc1", "v8.9.0-beta"])
def test_prerelease_tags_are_ignored(release: Release, tag: str) -> None:
    git(release.origin, "switch", "-q", "--detach", "release-8.x")
    release.commit_files("release candidate", tag=tag)
    git(release.origin, "switch", "-q", "release-8.x")
    git(release.origin, "tag", f"{tag}.on.branch", "release-8.x")
    git(release.origin, "switch", "-q", "main")
    git(release.clone, "fetch", "-q", "--tags")
    assert tag in git(release.clone, "tag").splitlines()

    plan = release.plan("8.x")

    assert plan["refusals"] == []
    assert plan["version"] == "8.1.3"
    assert plan["previous_tag"] == "v8.1.2"


def test_final_tag_off_the_branch_is_not_the_notes_base(release: Release) -> None:
    git(release.origin, "switch", "-q", "--detach", "release-10.x")
    release.commit_files("orphan", tag="v10.3.0.1")
    release.commit_files("orphan", tag="v9.9.9")
    git(release.origin, "switch", "-q", "main")
    git(release.clone, "fetch", "-q", "--tags")
    assert release.plan("10.x")["previous_tag"] == "v10.3.0"


@pytest.mark.parametrize(
    ("line", "lock", "tool"),
    [("10.x", "uv.lock", "uv"), ("10.x", "Cargo.lock", "cargo"), ("8.x", "uv.lock", "uv")],
    ids=["maturin-uv", "maturin-cargo", "pure-uv"],
)
def test_stale_lock(release: Release, line: str, lock: str, tool: str) -> None:
    release.on(f"release-{line}", lambda: release.commit_files("stale", **{lock: "stale\n"}))
    message = f"{lock} doesn't match the project at this commit: {tool}: the lock is stale"

    assert release.plan(line)["refusals"] == [message]

    checked = release.plan(line, check_only=True)
    assert checked["refusals"] == []
    assert checked["warnings"] == ([message] if tool == "cargo" else [])


def test_check_only_never_starts_uv_which_can_run_the_commits_code(
    release: Release, tmp_path: Path
) -> None:
    release.plan("10.x", check_only=True)
    (cargo,) = (tmp_path / "calls").read_text().splitlines()
    assert cargo.startswith("cargo metadata ")


def test_locks_are_checked_with_the_strict_commands(release: Release, tmp_path: Path) -> None:
    release.plan("10.x")
    uv, cargo = (tmp_path / "calls").read_text().splitlines()
    assert uv.startswith("uv lock --check --directory ")
    assert cargo.startswith("cargo metadata --locked --format-version=1 --manifest-path ")
    assert "--no-deps" not in cargo


def test_pythons_that_differ_from_the_classifiers(release: Release) -> None:
    release.on("release-10.x", lambda: release.commit("10.3.1", pythons=["3.12"]))
    assert release.plan("10.x")["refusals"] == [
        "the registry's Pythons (3.12, 3.13) differ from the classifiers in pyproject.toml (3.12)"
    ]


def test_required_run(release: Release) -> None:
    release.registry["lines"]["8.x"]["required_runs"] = ["on-pr.yaml"]
    sha = release.tip("release-8.x")
    refusal = [f"on-pr.yaml has no successful run at {sha}"]
    assert release.plan("8.x")["refusals"] == refusal

    failed = {"head_sha": sha, "conclusion": "failure", "html_url": "https://example.com/1"}
    elsewhere = {"head_sha": "0" * 40, "conclusion": "success", "html_url": "https://example.com/2"}
    release.runs = [failed, elsewhere]
    assert release.plan("8.x")["refusals"] == refusal

    release.runs.append({**failed, "conclusion": "success", "html_url": "https://example.com/3"})
    plan = release.plan("8.x")
    assert plan["refusals"] == []
    assert plan["required_runs"] == {"on-pr.yaml": "https://example.com/3"}


def test_check_only_reads_a_released_commit_without_the_network(
    release: Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    release.registry["lines"]["8.x"]["required_runs"] = ["on-pr.yaml"]
    monkeypatch.setattr(release, "fetch_json", None)
    plan = release.plan("8.x", "v8.1.2", check_only=True)
    assert plan["refusals"] == []
    assert plan["warnings"] == ["v8.1.2 is already tagged"]


def test_check_only_reads_a_commit_that_is_not_merged(
    release: Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_SHA", release.tip("main"))
    git(release.origin, "branch", "topic", "main")
    sha = release.on("topic", lambda: release.commit_files("not merged"))
    plan = release.plan("11.x", sha, check_only=True)
    assert plan["sha"] == sha
    assert plan["refusals"] == []
    assert plan["warnings"] == [f"{sha} is not on main yet"]


def test_check_only_reads_a_pull_request_head_off_the_line_branch(release: Release) -> None:
    git(release.origin, "branch", "backport", "release-10.x")
    sha = release.on("backport", lambda: release.commit_files("backport"))
    plan = release.plan("10.x", "backport", check_only=True)
    assert plan["sha"] == sha
    assert plan["refusals"] == []
    assert plan["warnings"] == [f"{sha} is not on release-10.x yet"]
    assert plan["start_tag"] == "v10.3.0"


@pytest.mark.parametrize(("line", "start"), [("8.x", "v8.1.2"), ("10.x", "v10.3.0")])
def test_start_tag_is_where_the_line_left_main(release: Release, line: str, start: str) -> None:
    branch = f"release-{line}"
    release.on(branch, lambda: release.commit_files("after the release", tag=f"v{line[:-2]}.9.9"))
    plan = release.plan(line, check_only=True)
    assert plan["previous_tag"] == f"v{line[:-2]}.9.9"
    assert plan["start_tag"] == start


def test_start_tag_of_the_current_line_is_its_latest_release(release: Release) -> None:
    assert release.plan("11.x", check_only=True)["start_tag"] == "v11.1.0"


def test_no_start_tag_without_a_release_of_the_line_on_main(release: Release) -> None:
    git(release.clone, "tag", "-d", "v10.3.0")
    assert release.plan("10.x", check_only=True)["start_tag"] is None

    git(release.clone, "update-ref", "-d", "refs/remotes/origin/main")
    assert release.plan("8.x", check_only=True)["start_tag"] is None


GLOB_NAMES = ["a[b].txt", "ab.txt", "a*c", "aXc", "q?", "qq", "back\\slash"]


def test_scan_scope_excludes_exactly_the_unchanged_files(release: Release) -> None:
    def backport() -> str:
        for name in GLOB_NAMES:
            (release.origin / name).write_text("x\n")
        release.commit_files("glob-like names", tag="v10.3.0-names")
        git(release.origin, "mv", "uv.lock", "moved.lock")
        git(release.origin, "rm", "-q", "docs/conf.py")
        return release.commit_files(
            "backport", **{"ab.txt": "changed\n", "a*c": "changed\n", "padded ": "new\n"}
        )

    sha = release.on("release-10.x", backport)
    scope = mod.scan_scope(release.clone, sha, "v10.3.0-names")

    assert scope["sha"] == sha
    assert scope["since"] == "v10.3.0-names"
    assert scope["changed"] == ["a*c", "ab.txt", "moved.lock", "padded "]
    git(release.clone, "switch", "-q", "--detach", sha)
    excludes = [f":(exclude){spec}" for spec in scope["exclude"]]
    left = git(release.clone, "ls-files", "-z", "--", *excludes).split("\0")
    assert sorted(path for path in left if path) == ["a*c", "ab.txt", "moved.lock", "padded "]


def test_scan_scope_never_excludes_a_path_a_pathspec_line_cannot_spell(release: Release) -> None:
    sha = release.on("release-10.x", lambda: release.commit_files("odd", **{"pad ": "x\n"}))
    scope = mod.scan_scope(release.clone, sha, sha)
    assert scope["changed"] == []
    assert "pad " not in scope["exclude"]
    assert "pad" not in scope["exclude"]
    assert "pyproject.toml" in scope["exclude"]


def test_scan_scope_without_a_start_reads_every_file(release: Release) -> None:
    sha = release.tip("release-10.x")
    scope = mod.scan_scope(release.clone, sha, None)
    files = git(release.clone, "ls-tree", "-r", "--name-only", sha).splitlines()
    assert scope["changed"] == files
    assert scope["exclude"] == []


def test_scan_scope_command_prints_the_document(
    release: Release, capsys: pytest.CaptureFixture[str]
) -> None:
    sha = release.tip("release-10.x")
    command = ["scan-scope", "--repo", str(release.clone), "--ref", sha, "--since", "v10.3.0"]
    assert mod.main(command) == 0
    scope = json.loads(capsys.readouterr().out)
    version_files = ["docs/conf.py", "pinecone/__init__.py", "pyproject.toml", "rust/Cargo.toml"]
    assert scope["changed"] == version_files

    assert mod.main([*command[:-2], "--since", ""]) == 0
    assert json.loads(capsys.readouterr().out)["exclude"] == []

    assert mod.main([*command[:3], "--ref", "nowhere"]) == 1
    assert "::error::'nowhere' names no commit" in capsys.readouterr().err


def test_plan_command_prints_the_document_and_fails_on_a_refusal(
    release: Release, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mod, "load_registry", lambda _path: release.registry)
    monkeypatch.setattr(mod, "fetch_json", release.fetch_json)
    command = ["plan", "--line", "10.x", "--repo", str(release.clone)]

    assert mod.main(command) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "10.3.1"

    assert mod.main([*command, "--ref", "v10.3.0"]) == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["refusals"] == [
        "v10.3.0 is already tagged",
        "10.3.0 is already on PyPI",
    ]
    assert output.err == "::error::v10.3.0 is already tagged\n::error::10.3.0 is already on PyPI\n"


@pytest.mark.parametrize(
    ("line", "version", "calls"),
    [("10.x", "10.3.2", ["uv lock", "cargo update --workspace"]), ("8.x", "8.1.4", ["uv lock"])],
    ids=["maturin", "pure"],
)
def test_set_version(
    release: Release,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    line: str,
    version: str,
    calls: list[str],
) -> None:
    monkeypatch.setattr(mod, "load_registry", lambda _path: release.registry)
    git(release.clone, "switch", "-q", f"release-{line}")
    assert mod.main(["set-version", "--line", line, version, "--tree", str(release.clone)]) == 0

    files = release.registry["lines"][line]["version_files"]
    assert {mod.read_version(release.clone, path) for path in files} == {version}
    changed = git(release.clone, "diff", "--stat").splitlines()
    assert len(changed) == len(files) + 1
    logged = (tmp_path / "calls").read_text().splitlines()
    assert [any(entry.startswith(call) for entry in logged) for call in calls] == [True] * len(
        calls
    )
    assert len(logged) == len(calls)


@pytest.mark.parametrize(
    ("line", "version", "message"),
    [
        ("10.x", "10.4.0rc1", "'10.4.0rc1' is not a final version"),
        ("10.x", "11.0.0", "version 11.0.0 doesn't belong to line 10.x"),
        ("11.x", "11.2.0", "is not a checkout of line 11.x: pyproject.toml has 10.3.1"),
    ],
)
def test_set_version_writes_nothing_when_it_refuses(
    release: Release,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    line: str,
    version: str,
    message: str,
) -> None:
    monkeypatch.setattr(mod, "load_registry", lambda _path: release.registry)
    git(release.clone, "switch", "-q", "release-10.x")
    assert mod.main(["set-version", "--line", line, version, "--tree", str(release.clone)]) == 1
    assert message in capsys.readouterr().err
    assert git(release.clone, "status", "--porcelain") == ""


def test_committed_registry_is_valid() -> None:
    assert mod.main(["validate"]) == 0


def _set(*path: Any, to: Any) -> Callable[[Registry], None]:
    def edit(registry: Registry) -> None:
        for key in path[:-1]:
            registry = registry[key]
        registry[path[-1]] = to

    return edit


def _drop(*path: Any) -> Callable[[Registry], None]:
    def edit(registry: Registry) -> None:
        for key in path[:-1]:
            registry = registry[key]
        del registry[path[-1]]

    return edit


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (_set("schema", to=2), "registry: schema must be 1, not 2"),
        (
            _set("lines", "10.x", "status", to="current"),
            "registry: exactly one line must be current, found 11.x, 10.x",
        ),
        (
            _set("lines", "10.x", "latest", to=True),
            "lines.10.x: latest = true is only for the current line",
        ),
        (
            _set("lines", "10.x", "docs", to="prod"),
            'lines.10.x: docs = "prod" is only for the current line',
        ),
        (_set("lines", "10.x", "brunch", to="x"), "lines.10.x: unknown key 'brunch'"),
        (_drop("lines", "10.x", "forbid"), "lines.10.x: missing key 'forbid'"),
        (
            _set("lines", "10.x", "python", to="3.12"),
            "lines.10.x: 'python' must be a list of strings",
        ),
        (_set("lines", "10.x", "python", to=["3"]), "lines.10.x: Python '3' is not a 3.N version"),
        (
            _set("lines", "10.x", "rust", to="stable"),
            "lines.10.x: rust must pin an exact toolchain, such as 1.98.0",
        ),
        (
            _set("lines", "8.x", "rust", to="1.98.0"),
            "lines.8.x: rust is set, but recipe 'pure-python' compiles none",
        ),
        (_set("lines", "10.x", "recipe", to="scons"), "lines.10.x: no recipe named 'scons'"),
        (
            _set("lines", "10.x", "status", to="old"),
            "lines.10.x: status 'old' is not one of ('current', 'maintained', 'retired')",
        ),
        (
            _set("lines", "10.x", "docs", to="beta"),
            "lines.10.x: docs 'beta' is not one of ('prod', 'none')",
        ),
        (
            _set("lines", "10.x", "version_files", to=["VERSION"]),
            "lines.10.x: don't know how to read a version from 'VERSION'",
        ),
        (
            _set("lines", "8.x", "branch", to="main"),
            "registry: branch 'main' is listed 2 times",
        ),
        (_set("lines", "10.x", "suites", to=[]), "lines.10.x: no test suites"),
        (_set("lines", "10.x", "checks", "run", to=[]), "lines.10.x.checks: no commands to run"),
        (_drop("lines", "10.x", "checks", "setup"), "lines.10.x.checks: missing key 'setup'"),
        (
            _drop("lines", "10.x", "integration", "secrets"),
            "lines.10.x.integration: missing key 'secrets'",
        ),
        (
            _drop("recipes", "maturin-abi3", "wheels", 0, "runner"),
            "recipes.maturin-abi3.wheels[0]: missing key 'runner'",
        ),
        (
            _drop("recipes", "maturin-abi3", "protoc"),
            "recipes.maturin-abi3: a maturin recipe needs protoc",
        ),
    ],
    ids=lambda value: value.split(": ", 1)[1][:40] if isinstance(value, str) else "",
)
def test_validate_rejects(edit: Callable[[Registry], None], problem: str) -> None:
    registry = fresh_registry()
    assert mod.registry_problems(registry) == []
    edit(registry)
    assert mod.registry_problems(registry) == [problem]


CALLER = """\
name: Release
on:
  workflow_dispatch:
    inputs:
      line:
        description: 'SDK line: which one'
        type: choice
        options:
          - '11.x'  # current
          - "10.x"
          - 8.x
      ref:
        type: string
jobs:
  plan:
    runs-on: ubuntu-latest
    steps:
      - run: |
          secrets:
  test:
    uses: ./.github/workflows/_line-test.yml
    secrets:
      PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}
"""


def _workflow_problems(tmp_path: Path, name: str, text: str) -> list[str]:
    (tmp_path / name).write_text(text)
    problems: list[str] = mod.workflow_problems(REGISTRY, tmp_path)
    return problems


@pytest.mark.parametrize("name", ["release-prod.yaml", "line-check.yml"])
def test_line_options_match_the_registry(tmp_path: Path, name: str) -> None:
    assert _workflow_problems(tmp_path, name, CALLER) == []
    flow = CALLER.replace("options:\n", "options: ['11.x', \"10.x\", 8.x]\n")
    flow = "\n".join(line for line in flow.splitlines() if not line.startswith("          - "))
    assert _workflow_problems(tmp_path, name, flow) == []

    for edited, offered in [
        (CALLER.replace("          - 8.x\n", ""), "11.x, 10.x"),
        (CALLER.replace("- 8.x\n", "- 8.x\n          - 7.x\n"), "11.x, 10.x, 8.x, 7.x"),
        (CALLER.replace("options:", "choices:"), "nothing"),
    ]:
        assert _workflow_problems(tmp_path, name, edited) == [
            f"{name}: the line input offers {offered}, but the registry's lines are 11.x, 10.x, 8.x"
        ]


def test_workflow_without_a_line_input_has_nothing_to_compare(tmp_path: Path) -> None:
    text = CALLER.replace("      line:\n", "      other:\n")
    assert _workflow_problems(tmp_path, "release-prod.yaml", text) == []


@pytest.mark.parametrize(
    ("before", "after", "problem"),
    [
        (
            "PINECONE_API_KEY: ${{",
            "OTHER_KEY: ${{",
            "caller.yml: job test doesn't pass the secret PINECONE_API_KEY, "
            "which a line's integration tests need",
        ),
        (
            "    secrets:\n      PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}\n",
            "",
            "caller.yml: job test doesn't pass the secret PINECONE_API_KEY, "
            "which a line's integration tests need",
        ),
        (
            "    secrets:\n      PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}\n",
            "    secrets: inherit\n",
            "caller.yml: job test must pass secrets by name, not inherit",
        ),
    ],
    ids=["renamed", "missing", "inherit"],
)
def test_callers_pass_every_integration_secret(
    tmp_path: Path, before: str, after: str, problem: str
) -> None:
    assert _workflow_problems(tmp_path, "caller.yml", CALLER) == []
    assert before in CALLER
    assert _workflow_problems(tmp_path, "caller.yml", CALLER.replace(before, after)) == [problem]


def test_line_test_workflow_declares_every_integration_secret(tmp_path: Path) -> None:
    text = "on:\n  workflow_call:\n    secrets:\n      PINECONE_API_KEY:\n        required: false\n"
    assert _workflow_problems(tmp_path, "_line-test.yml", text) == []
    renamed = text.replace("PINECONE_API_KEY", "OTHER_KEY")
    assert _workflow_problems(tmp_path, "_line-test.yml", renamed) == [
        "_line-test.yml: doesn't declare the secret PINECONE_API_KEY, "
        "which a line's integration tests need"
    ]


def test_validate_command_fails_on_a_bad_registry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (REPO_ROOT / ".github" / "release-lines.toml").read_text()
    path = tmp_path / "lines.toml"
    path.write_text(text.replace("latest = false", "latest = true"))
    assert mod.main(["--registry", str(path), "validate"]) == 1
    assert "::error::lines.10.x: latest = true" in capsys.readouterr().err


def test_ci_validates_the_registry() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "on-push.yml").read_text()
    assert "scripts/release/lines.py validate" in workflow
