from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / ".vale" / "pr-description.ini"
STYLE = REPO_ROOT / ".vale" / "styles" / "PRDescription"
FIXTURES = Path(__file__).resolve().parent / "pr_descriptions"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pr-prose.yml"

VALE = shutil.which("vale")
needs_vale = pytest.mark.skipif(VALE is None, reason="vale not installed")


def _vale(path: Path) -> tuple[int, list[dict[str, Any]]]:
    assert VALE is not None
    proc = subprocess.run(  # noqa: S603 — fixed argv, vale resolved via shutil.which
        [VALE, "--config", str(CONFIG), "--minAlertLevel=suggestion", "--output=JSON", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    alerts: list[dict[str, Any]] = [a for found in json.loads(proc.stdout).values() for a in found]
    return proc.returncode, alerts


def _errors(alerts: list[dict[str, Any]]) -> set[str]:
    return {a["Check"] for a in alerts if a["Severity"] == "error"}


def _words(n: int) -> str:
    return " ".join(["word"] * n)


def _sentences(*lengths: int) -> str:
    return " ".join(_words(n) + "." for n in lengths)


def _cell(text: str) -> str:
    return f"| Concept | In plain words |\n| --- | --- |\n| Recursion | {text} |"


@needs_vale
def test_wall_of_text_fails_on_its_long_paragraph() -> None:
    code, alerts = _vale(FIXTURES / "wall_of_text.md")
    assert code == 1
    errors = [a for a in alerts if a["Severity"] == "error"]
    assert {(a["Line"], a["Check"]) for a in errors} == {
        (36, "PRDescription.ParagraphLength"),
        (36, "PRDescription.ParagraphWords"),
    }


@needs_vale
def test_bulleted_description_passes_with_no_alerts() -> None:
    code, alerts = _vale(FIXTURES / "skimmable.md")
    assert (code, alerts) == (0, [])


@needs_vale
@pytest.mark.parametrize(
    ("rule", "over", "at_limit"),
    [
        ("ParagraphLength", _sentences(3, 3, 3, 3, 3), _sentences(3, 3, 3, 3)),
        ("ParagraphWords", _sentences(25, 25, 25, 26), _sentences(25, 25, 25, 25)),
        ("SentenceLength", _sentences(51), _sentences(50)),
        ("BulletLength", "- " + _sentences(34, 34, 33), "- " + _sentences(34, 33, 33)),
        ("HeadingLength", "## " + _words(9), "## " + _words(8)),
        ("HeadingPunctuation", "## Notes for reviewers:", "## Notes for reviewers"),
        ("CellWords", _cell(_sentences(20, 21)), _cell(_sentences(20, 20))),
        ("CellSentences", _cell(_sentences(2, 2, 2)), _cell(_sentences(2, 2))),
    ],
    ids=[
        "ParagraphLength",
        "ParagraphWords",
        "SentenceLength",
        "BulletLength",
        "HeadingLength",
        "HeadingPunctuation",
        "CellWords",
        "CellSentences",
    ],
)
def test_error_rule_fires_only_past_its_limit(
    tmp_path: Path, rule: str, over: str, at_limit: str
) -> None:
    check = f"PRDescription.{rule}"
    over_md = tmp_path / "over.md"
    over_md.write_text(over + "\n", encoding="utf-8")
    at_limit_md = tmp_path / "at_limit.md"
    at_limit_md.write_text(at_limit + "\n", encoding="utf-8")

    code, alerts = _vale(over_md)
    assert code == 1
    assert check in _errors(alerts)
    assert check not in _errors(_vale(at_limit_md)[1])


@needs_vale
def test_title_case_heading_warns_without_failing(tmp_path: Path) -> None:
    body = tmp_path / "body.md"
    body.write_text("## What Changed\n\n## Testing / Evidence\n", encoding="utf-8")
    code, alerts = _vale(body)
    assert code == 0
    assert [(a["Line"], a["Check"], a["Severity"]) for a in alerts] == [
        (1, "PRDescription.HeadingCase", "warning")
    ]


def test_every_rule_is_documented() -> None:
    readme = (STYLE / "README.md").read_text(encoding="utf-8")
    rules = sorted(p.stem for p in STYLE.glob("*.yml"))
    assert rules
    assert [r for r in rules if f"`{r}`" not in readme] == []


def test_workflow_passes_the_body_through_env_not_into_run() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML reads the bare `on:` key as True.
    assert workflow[True]["pull_request"]["types"] == [
        "opened",
        "edited",
        "reopened",
        "synchronize",
        "ready_for_review",
    ]
    steps = workflow["jobs"]["pr-prose"]["steps"]
    assert all("${{" not in step.get("run", "") for step in steps)
    lint = next(s for s in steps if s.get("name") == "Vale on the PR description")
    assert lint["env"]["PR_BODY"] == "${{ github.event.pull_request.body }}"
    assert "--config .vale/pr-description.ini" in lint["run"]
