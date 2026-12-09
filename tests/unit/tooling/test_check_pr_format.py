"""Tests for scripts/check_pr_format.py, the PR title and description check."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_pr_format.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "pr-format.yml"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_pr_format", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fmt = _load_script()

GOOD_BODY = """## Problem
Something broke.

## Solution{TRAIL}
Fixed it.

## User impact

```python
pc.indexes.create(name="x")
```

## Concepts used
A concept.

## Notes for reviewers
Look here.

## Testing / Evidence
Ran the tests.

## Extra
Extra sections are fine.
""".replace("{TRAIL}", "  ")


TAIL = "\n## Concepts used\nc\n\n## Notes for reviewers\nn\n\n## Testing / Evidence\nt\n"
MISSING_SOLUTION = "Missing '## Solution' heading: what this change does about it."


@pytest.mark.parametrize(
    "title",
    [
        "fix: stop waiting",
        "feat(admin): add roles",
        "refactor!: drop helper",
        "ci(pr)!: check format",
    ],
)
def test_good_titles(title):
    assert fmt.check_title(title) == []


@pytest.mark.parametrize(
    ("title", "needle"),
    [
        ("Fix: thing", "lower-case"),
        ("feature: thing", "not one of"),
        ("fix: ", "description after ': ' is empty"),
        ("fix:   ", "description after ': ' is empty"),
        ("fix thing", "type(optional-scope)"),
        ("fix(): thing", "scope is empty"),
    ],
)
def test_bad_titles(title, needle):
    errors = fmt.check_title(title)
    assert any(needle in e for e in errors), errors


def test_good_body_passes():
    assert fmt.check_body(GOOD_BODY) == []


def test_crlf_body_passes():
    assert fmt.check_body(GOOD_BODY.replace("\n", "\r\n")) == []


def test_missing_section():
    errors = fmt.check_body(GOOD_BODY.replace("## Solution  \nFixed it.\n\n", ""))
    assert errors == ["Missing '## Solution' heading: what this change does about it."]


@pytest.mark.parametrize(
    ("section", "content", "purpose"),
    [
        ("Concepts used", "A concept.", "teaches an unfamiliar reviewer"),
        ("Notes for reviewers", "Look here.", "what to pay attention to"),
        ("Testing / Evidence", "Ran the tests.", "one-off verification"),
    ],
)
def test_each_new_section_is_required(section, content, purpose):
    body = GOOD_BODY.replace(f"## {section}\n{content}\n\n", "")
    errors = fmt.check_body(body)
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"Missing '## {section}' heading:")
    assert purpose in errors[0]


@pytest.mark.parametrize(
    ("section", "content"),
    [
        ("Concepts used", "A concept."),
        ("Notes for reviewers", "Look here."),
        ("Testing / Evidence", "Ran the tests."),
    ],
)
def test_each_new_section_must_be_non_empty(section, content):
    body = GOOD_BODY.replace(f"## {section}\n{content}\n", f"## {section}\n")
    assert fmt.check_body(body) == [f"'## {section}' section is empty."]


def test_new_section_headings_match_case_insensitively():
    body = GOOD_BODY.replace("## Concepts used", "## concepts USED").replace(
        "## Testing / Evidence", "## testing / evidence"
    )
    assert fmt.check_body(body) == []


def test_workflow_checks_draft_prs():
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text())
    assert set(workflow[True]["pull_request"]["types"]) == {
        "opened",
        "edited",
        "reopened",
        "synchronize",
        "ready_for_review",
    }
    condition = workflow["jobs"]["check"]["if"]
    assert "github.event.pull_request.draft" not in condition


def test_out_of_order():
    body = GOOD_BODY.replace("## Problem\nSomething broke.\n\n", "") + "\n## Problem\ny\n"
    assert any("out of order" in e for e in fmt.check_body(body))


def test_empty_section():
    body = GOOD_BODY.replace("Something broke.\n", "")
    assert fmt.check_body(body) == ["'## Problem' section is empty."]


def test_user_impact_needs_code_block():
    body = "## Problem\nx\n## Solution\ny\n## User impact\nNone.\n" + TAIL
    assert fmt.check_body(body) == ["'## User impact' has no fenced code block (```)."]


def test_heading_inside_code_block_is_ignored():
    body = "## Problem\nx\n```\n## Solution\n```\n## User impact\n```\nz\n```\n" + TAIL
    assert fmt.check_body(body) == [MISSING_SOLUTION]


def test_inner_shorter_fence_does_not_close_outer_fence():
    body = (
        "## Problem\nx\n\n````md\nOpen a block with:\n```\n````\n\n"
        "## Solution\ny\n\n## User impact\n\n```\nz\n```\n" + TAIL
    )
    assert fmt.check_body(body) == []


def test_tilde_line_does_not_close_backtick_fence():
    body = "## Problem\nx\n```\n~~~\n## Solution\n```\n## User impact\n```\nz\n```\n" + TAIL
    assert fmt.check_body(body) == [MISSING_SOLUTION]


def test_indented_fence_is_not_a_code_block():
    body = "## Problem\nx\n## Solution\ny\n## User impact\nNone.\n    ```\n" + TAIL
    assert fmt.check_body(body) == ["'## User impact' has no fenced code block (```)."]


def test_no_mistakes_template_fails():
    body = "## Intent\nDo things.\n\n## Pipeline\nReview passed.\n"
    assert len(fmt.check_body(body)) == 6


def test_main_reports_errors(monkeypatch, capsys):
    monkeypatch.setenv("PR_TITLE", "Update stuff")
    monkeypatch.setenv("PR_BODY", "")
    assert fmt.main() == 1
    out = capsys.readouterr().out
    assert out.count("::error::") == 8
    assert "Expected format" in out


def test_main_passes(monkeypatch):
    monkeypatch.setenv("PR_TITLE", "fix: thing")
    monkeypatch.setenv("PR_BODY", GOOD_BODY)
    assert fmt.main() == 0


@pytest.mark.parametrize(
    ("text", "ref"),
    [
        ("Read from pinecone-db at 2ee6fc0130.", "pinecone-db"),
        ("Tracked in pinecone-io/pinecone-db#24964.", "pinecone-db"),
        ("See https://github.com/pinecone-io/pinecone-db/pull/5.", "pinecone-db"),
        ("`pc-validation/src/error.rs:298-301`", "pc-validation/src/error.rs:298-301"),
        (
            "in svc-request-log-writer/src/request_log_writer.rs",
            "svc-request-log-writer/src/request_log_writer.rs",
        ),
        ("the svc-request-log-writer service", "svc-request-log-writer"),
        ("see crates/pc-validation/src/error.rs", "pc-validation/src/error.rs"),
        ("(pc-validation/src/error.rs)", "pc-validation/src/error.rs"),
        ('"svc-request-log-writer/src/lib.rs"', "svc-request-log-writer/src/lib.rs"),
    ],
)
def test_server_references_are_flagged(text, ref):
    errors = fmt.check_server_refs(GOOD_BODY + text)
    assert len(errors) == 1, errors
    assert ref in errors[0]
    assert "as the SDK observes it" in errors[0]


@pytest.mark.parametrize(
    "text",
    [
        "Changed `rust/src/transport.rs` and rust/src/retry.rs.",
        "`./rust/src/lib.rs`",
        "`pinecone/grpc/index_grpc.py` and `tests/unit/tooling/`",
        "Call pc.indexes.create(...) then pc.index(name).",
        "a `grpc-status` header on HTTP 200",
        "Upstream tonic/src/status.rs:120 maps the code.",
        "Works around hyper-util/src/client/legacy/connect.rs.",
        "Built in target/x86_64-pc-windows-msvc/release.",
        "Wheels for aarch64-pc-windows-msvc and x86_64-pc-windows-msvc/.",
        "Target `x86_64-pc-windows-msvc/` only.",
    ],
)
def test_sdk_references_are_not_flagged(text):
    assert fmt.check_server_refs(GOOD_BODY + text) == []


def test_main_reports_server_references(monkeypatch, capsys):
    monkeypatch.setenv("PR_TITLE", "fix: thing")
    monkeypatch.setenv("PR_BODY", GOOD_BODY + "See pinecone-db.\n")
    assert fmt.main() == 1
    assert "server internals" in capsys.readouterr().out
