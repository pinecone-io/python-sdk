"""``scripts/check_architecture_label.py`` against a GitHub API made of dictionaries."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "check_architecture_label.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "architecture-label.yml"

_spec = importlib.util.spec_from_file_location("check_architecture_label", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
sys.modules["check_architecture_label"] = mod
_spec.loader.exec_module(mod)

REPO = "octo/sdk"
PYPROJECT = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
ON_PUSH = (REPO_ROOT / ".github" / "workflows" / "on-push.yml").read_text(encoding="utf-8")


class FakeGitHub:
    """Serves one pull request, and the old and new text of the files it changes."""

    def __init__(
        self,
        *paths: str,
        labels: tuple[str, ...] = (),
        texts: dict[str, tuple[str, str]] | None = None,
        renamed_from: str | None = None,
        changed_files: int | None = None,
    ) -> None:
        self.files: list[dict[str, str]] = [{"filename": path} for path in paths]
        if renamed_from is not None:
            self.files[0]["previous_filename"] = renamed_from
        self.texts = texts or {}
        self.pull = {
            "number": 7,
            "labels": [{"name": label} for label in labels],
            "changed_files": changed_files if changed_files is not None else len(paths),
            "base": {"sha": "tip-of-main"},
            "head": {"sha": "head"},
        }

    def __call__(self, path: str, *, raw: bool = False) -> str:
        path = path.removeprefix(f"repos/{REPO}/")
        if path == "pulls/7":
            return json.dumps(self.pull)
        if path.startswith("pulls/7/files?per_page=100&page="):
            first = (int(path.rpartition("=")[2]) - 1) * 100
            return json.dumps(self.files[first : first + 100])
        if path == "compare/tip-of-main...head":
            return json.dumps({"merge_base_commit": {"sha": "fork-point"}})
        name, _, ref = path.removeprefix("contents/").partition("?ref=")
        assert raw
        return self.texts[name][["fork-point", "head"].index(ref)]


def _run(github: FakeGitHub) -> int:
    result = mod.main(github, REPO, "7")
    assert isinstance(result, int)
    return result


def _replaced(text: str, old: str, new: str) -> tuple[str, str]:
    assert text.count(old) >= 1
    return text, text.replace(old, new, 1)


@pytest.mark.parametrize(
    "path",
    [
        "tests/unit/architecture/index_client_methods.txt",
        "tests/unit/architecture/test_client_shape.py",
        ".github/CODEOWNERS",
        ".github/workflows/architecture-label.yml",
        "scripts/check_architecture_label.py",
    ],
)
def test_a_design_change_needs_the_label(path: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(FakeGitHub("pinecone/index/__init__.py", path)) == 1
    output = capsys.readouterr().out
    assert "changes a design rule" in output
    assert f"  {path}\n" in output
    assert "change your code" in output
    assert "maintainer then adds the `architecture-change` label" in output
    assert (
        "Deleting an exemption that no longer applies is correct. Keep the deletion, and ask a "
        "maintainer to add the `architecture-change` label."
    ) in " ".join(output.split())
    assert "pinecone/index/__init__.py" not in output

    assert _run(FakeGitHub(path, labels=("bug", "architecture-change"))) == 0
    assert _run(FakeGitHub(path, labels=("bug",))) == 1


def test_ordinary_work_needs_no_label() -> None:
    assert _run(FakeGitHub("pinecone/index/__init__.py", "tests/unit/test_index.py")) == 0


def test_moving_a_test_out_of_the_directory_needs_the_label() -> None:
    old = "tests/unit/architecture/test_client_shape.py"
    assert _run(FakeGitHub("tests/unit/test_client_shape.py", renamed_from=old)) == 1


@pytest.mark.parametrize(
    ("path", "texts"),
    [
        ("pyproject.toml", _replaced(PYPROJECT, '"httpx', '"httpx2')),
        ("pyproject.toml", _replaced(PYPROJECT, "# TID253:", "# TID253 again:")),
        (".github/workflows/on-push.yml", _replaced(ON_PUSH, "  unit-tests:", "  unit:")),
    ],
    ids=["a dependency", "a comment by the bans", "another CI job"],
)
def test_other_edits_to_a_shared_file_need_no_label(path: str, texts: tuple[str, str]) -> None:
    assert _run(FakeGitHub(path, texts={path: texts})) == 0


@pytest.mark.parametrize(
    ("path", "texts", "what"),
    [
        ("pyproject.toml", _replaced(PYPROJECT, '"pydantic".msg', '"pydantix".msg'), "import bans"),
        ("pyproject.toml", _replaced(PYPROJECT, '["pandas", ', "["), "import bans"),
        (
            ".github/workflows/on-push.yml",
            _replaced(ON_PUSH, "pytest tests/unit/architecture -q", "pytest --co -q"),
            "Architecture job",
        ),
        (
            ".github/workflows/on-push.yml",
            _replaced(ON_PUSH, "  architecture:", "  renamed:"),
            "Architecture job",
        ),
    ],
    ids=["a ban", "a lazy import", "the job's command", "the job's name"],
)
def test_guarded_edits_to_a_shared_file_need_the_label(
    path: str, texts: tuple[str, str], what: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(FakeGitHub(path, texts={path: texts})) == 1
    assert f"{path} (the " in (output := capsys.readouterr().out)
    assert what in output


def test_the_guarded_sections_are_found_in_the_real_files() -> None:
    assert '"pydantic".msg' in mod.import_bans(PYPROJECT)
    assert "banned-module-level-imports" in mod.import_bans(PYPROJECT)
    assert "[tool.ruff.lint.isort]" not in mod.import_bans(PYPROJECT)
    job = mod.architecture_job(ON_PUSH)
    assert job.count("pytest tests/unit/architecture") == 2
    assert "unit-tests:" not in job


def test_every_page_of_files_is_read() -> None:
    paths = [f"docs/{number}.md" for number in range(150)]
    assert _run(FakeGitHub(*paths, "tests/unit/architecture/README.md")) == 1


def test_a_list_github_cut_short_is_not_judged() -> None:
    with pytest.raises(SystemExit, match="listed 1 of the 5000 files"):
        _run(FakeGitHub("docs/a.md", changed_files=5000))


def test_the_workflow_never_runs_the_pull_requests_code() -> None:
    workflow: dict[Any, Any] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow[True]
    assert list(triggers) == ["pull_request_target"]
    types = triggers["pull_request_target"]["types"]
    assert {"opened", "edited", "synchronize", "labeled", "unlabeled"} <= set(types)

    (job,) = workflow["jobs"].values()
    assert set(job["permissions"].values()) == {"read"}
    checkout, run = job["steps"]
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    assert checkout["with"]["persist-credentials"] is False
    assert "${{" not in run["run"]
