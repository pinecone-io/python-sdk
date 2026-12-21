from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "check_public_sync.py"

_spec = importlib.util.spec_from_file_location("check_public_sync", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def commit(repo: Path, name: str, content: str, message: str) -> str:
    (repo / name).write_text(content)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    for key, value in {
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)

    internal = tmp_path / "internal"
    public = tmp_path / "public"
    internal.mkdir()
    git(internal, "init", "-q", "-b", "main")
    commit(internal, "version.txt", "1.0.0\n", "feat: first")
    git(tmp_path, "clone", "-q", str(internal), str(public))
    commit(public, "version.txt", "1.1.0\n", "release: 1.1.0")
    return internal, public


def run(internal: Path, public: Path) -> int:
    status: int = mod.main(["--repo", str(internal), "--public-url", str(public)])
    return status


def squash_public(internal: Path, public: Path) -> None:
    git(internal, "fetch", "-q", str(public), "main")
    git(internal, "merge", "-q", "--squash", "FETCH_HEAD")
    git(internal, "commit", "-q", "-m", "release: 1.1.0 (#2)")


def merge_public(internal: Path, public: Path) -> None:
    git(internal, "fetch", "-q", str(public), "main")
    git(internal, "merge", "-q", "--no-ff", "-m", "Merge public release", "FETCH_HEAD")


def assert_squash_reported(output: str, public: Path) -> None:
    assert output.startswith("::error::")
    assert output.count("\n") == 1
    assert git(public, "rev-parse", "HEAD") in output
    assert "release: 1.1.0" in output
    assert "Create a merge commit" in output


def test_merged_release_passes_silently(
    repos: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    merge_public(internal, public)
    commit(internal, "later.txt", "x\n", "feat: later")
    assert run(internal, public) == 0
    assert capsys.readouterr().out == ""


def test_pending_release_passes_with_a_notice(
    repos: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    commit(internal, "other.txt", "x\n", "feat: unrelated")
    assert run(internal, public) == 0
    output = capsys.readouterr().out
    assert output.startswith("::notice::")
    assert git(public, "rev-parse", "HEAD") in output


def test_squashed_release_fails(
    repos: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    squash_public(internal, public)
    assert run(internal, public) == 1
    assert_squash_reported(capsys.readouterr().out, public)


def test_squashed_release_still_fails_after_later_commits(
    repos: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    squash_public(internal, public)
    commit(internal, "later.txt", "x\n", "feat: later")
    assert run(internal, public) == 1
    assert_squash_reported(capsys.readouterr().out, public)


def test_release_squashed_after_main_moved_on_fails(
    repos: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    commit(internal, "other.txt", "x\n", "ci: landed before the squash")
    squash_public(internal, public)
    assert git(internal, "rev-parse", "HEAD^{tree}") != git(public, "rev-parse", "HEAD^{tree}")
    assert run(internal, public) == 1
    assert_squash_reported(capsys.readouterr().out, public)


def test_several_public_commits_squashed_together_fail(
    repos: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    commit(public, "notes.txt", "notes\n", "docs: release notes")
    squash_public(internal, public)
    assert run(internal, public) == 1
    assert git(public, "rev-parse", "HEAD") in capsys.readouterr().out


def test_squash_is_reported_behind_a_newer_public_commit(
    repos: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    squashed = git(public, "rev-parse", "HEAD")
    squash_public(internal, public)
    newest = commit(public, "version.txt", "1.2.0\n", "release: 1.2.0")
    assert run(internal, public) == 1
    output = capsys.readouterr().out
    assert f"Public commit {squashed} (release: 1.1.0)" in output
    assert f"merges public commit {newest}" in output


def test_merging_the_public_commit_clears_the_failure(repos: tuple[Path, Path]) -> None:
    internal, public = repos
    squash_public(internal, public)
    assert run(internal, public) == 1
    merge_public(internal, public)
    assert run(internal, public) == 0


def test_shallow_clone_is_an_error(
    repos: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    internal, public = repos
    commit(internal, "other.txt", "x\n", "feat: second")
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", internal.as_uri(), str(shallow))
    assert run(shallow, public) == 2
    assert "shallow" in capsys.readouterr().out


def test_unreachable_public_repo_is_an_error(
    repos: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    internal, _ = repos
    assert run(internal, tmp_path / "missing") == 2
    assert capsys.readouterr().out.startswith("::error::")
