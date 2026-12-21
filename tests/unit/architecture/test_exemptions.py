"""Every exemption uses the one marker format, has a reason, and still applies."""

from __future__ import annotations

import pytest

from tests.unit.architecture._exemptions import (
    MARKER_NAMES,
    Finding,
    Marker,
    allowed_on,
    markers_in,
    names_listed_in,
    without_listed,
    without_marked,
)
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce

RULE = RULES["S3"]


def _unknown_markers(path: str, source: str) -> list[str]:
    return [
        f"{path}:{marker.line}  no check reads the marker name {marker.name!r}"
        for marker in markers_in(source)
        if marker.name not in MARKER_NAMES
    ]


def test_every_marker_names_a_check() -> None:
    files = [p for d in ("pinecone", "tests") for p in sorted((REPO_ROOT / d).rglob("*.py"))]
    assert len(files) > 500
    enforce(
        RULE,
        [
            problem
            for path in files
            for problem in _unknown_markers(
                path.relative_to(REPO_ROOT).as_posix(), path.read_text(encoding="utf-8")
            )
        ],
        change=f"spell the marker name as one of {', '.join(sorted(MARKER_NAMES))}, or delete it",
    )


def test_a_misspelled_marker_is_reported() -> None:
    source = "import x  # sdk-lint: allow import-layers - typo\n"
    assert _unknown_markers("x.py", source) == [
        "x.py:1  no check reads the marker name 'import-layers'"
    ]


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("# sdk-lint: allow url-scheme - why", ("url-scheme", "why")),
        ("# noqa: X1  # sdk-lint: allow url-scheme - why - really", ("url-scheme", "why - really")),
        ("# sdk-lint: allow url-scheme", ("url-scheme", "")),
        ("# sdk-lint: allow url-scheme -", None),
        ("# sdk-lint: allow", ("", "")),
        ("# api-version-literal: ok - old format", None),
    ],
)
def test_the_marker_format(comment: str, expected: tuple[str, str] | None) -> None:
    found = [(m.name, m.reason) for m in markers_in(f"x = 1  {comment}\n")]
    assert found == ([expected] if expected else [])


def test_a_marker_inside_a_string_is_not_a_marker() -> None:
    assert markers_in("x = '# sdk-lint: allow url-scheme - why'\n") == []


def test_a_marker_excuses_a_finding_on_any_of_its_lines() -> None:
    source = "f(\n    1,\n)  # sdk-lint: allow url-scheme - why\n"
    finding = Finding("x.py", 1, "bad", last_line=3)
    assert without_marked("url-scheme", "x.py", source, [finding]) == ([], [])
    one_line = Finding("x.py", 1, "bad")
    assert without_marked("url-scheme", "x.py", source, [one_line]) == (
        [one_line],
        ["x.py:3  this url-scheme marker excuses nothing"],
    )


def test_a_marker_for_another_check_excuses_nothing_here() -> None:
    source = "x = 1  # sdk-lint: allow import-layer - why\n"
    finding = Finding("x.py", 1, "bad")
    assert without_marked("url-scheme", "x.py", source, [finding]) == ([finding], [])
    assert markers_in(source) == [Marker(1, "import-layer", "why")]


def test_a_marker_needs_a_reason() -> None:
    source = "x = 1  # sdk-lint: allow url-scheme\n"
    assert without_marked("url-scheme", "x.py", source, [Finding("x.py", 1, "bad")]) == (
        [],
        ["x.py:1  this url-scheme marker has no reason"],
    )


def test_a_table_entry_needs_a_reason_and_a_finding() -> None:
    remaining, problems = without_listed(
        "t.py TABLE",
        {"kept": "why", "bare": " ", "gone": "why"},
        [("kept", "x.py:1  a"), ("bare", "x.py:2  b"), ("new", "x.py:3  c")],
    )
    assert remaining == ["x.py:3  c"]
    assert problems == [
        "t.py TABLE  bare is exempt without a reason",
        "t.py TABLE  gone is exempt but no longer breaks the rule",
    ]


def test_an_allowlist_line_is_a_name_and_a_reason() -> None:
    assert names_listed_in("# header\n\nupsert - vector operation\nA: b - x - y\nbare\n") == [
        ("upsert", "vector operation"),
        ("A: b", "x - y"),
        ("bare", ""),
    ]


def test_an_allowlist_line_can_name_one_class() -> None:
    text = "query - a\nIndex: ping - b\nGrpcIndex: pong - c\n"
    assert allowed_on("Index", text) == {"query": "a", "ping": "b"}
