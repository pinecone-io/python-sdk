"""Every exemption uses the one marker format, has a reason, and still applies."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import (
    MARKERS,
    Finding,
    Marker,
    allowed_on,
    files_read_for,
    markers_in,
    names_listed_in,
    without_listed,
    without_marked,
)
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce

RULE = RULES["S3"]


def _python_files(root: Path) -> list[Path]:
    return [
        path
        for directory in ("docs", "pinecone", "scripts", "tests")
        for pattern in ("*.py", "*.pyi")
        for path in sorted((root / directory).rglob(pattern))
    ]


def unread_markers(root: Path) -> list[str]:
    """Each marker under *root* that is malformed, or that no check reads where it stands."""
    read = {name: set(files_read_for(name, root)) for name in MARKERS}
    problems = []
    for path in _python_files(root):
        rel = path.relative_to(root).as_posix()
        for marker in markers_in(path.read_text(encoding="utf-8")):
            if not marker.name:
                problems.append(f"{rel}:{marker.line}  this sdk-lint marker is malformed")
            elif path not in read.get(marker.name, ()):
                problems.append(
                    f"{rel}:{marker.line}  no check reads a {marker.name!r} marker in this file"
                )
    return problems


def test_every_marker_is_read_by_a_check() -> None:
    assert len(_python_files(REPO_ROOT)) > 500
    enforce(
        RULE,
        unread_markers(REPO_ROOT),
        change="delete the marker, or write it as `# sdk-lint: allow <name> - <reason>` in a file "
        f"its check reads, where <name> is one of {', '.join(sorted(MARKERS))}",
    )


@pytest.mark.parametrize(
    ("rel", "marker", "problem"),
    [
        ("pinecone/x.py", "allow import-layers - typo", "no check reads a 'import-layers' marker"),
        ("tests/x.py", "allow pinecone-host - fixture", "no check reads a 'pinecone-host' marker"),
        ("scripts/x.py", "allow url-scheme - why", "no check reads a 'url-scheme' marker"),
        ("pinecone/x.pyi", "allow import-layer - why", "no check reads a 'import-layer' marker"),
        (
            "pinecone/_internal/constants.py",
            "allow api-version-literal - why",
            "no check reads a 'api-version-literal' marker",
        ),
        ("pinecone/x.py", "allow url-scheme stale note", "this sdk-lint marker is malformed"),
    ],
)
def test_a_marker_no_check_reads_is_reported(
    rel: str, marker: str, problem: str, tmp_path: Path
) -> None:
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_text(f"x = 1  # sdk-lint: {marker}\n", encoding="utf-8")
    (found,) = unread_markers(tmp_path)
    assert found.startswith(f"{rel}:1  {problem}")


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("# sdk-lint: allow url-scheme - why", ("url-scheme", "why")),
        ("# noqa: X1  # sdk-lint: allow url-scheme - why - really", ("url-scheme", "why - really")),
        ("# sdk-lint: allow url-scheme", ("url-scheme", "")),
        ("# sdk-lint: allow url-scheme -", ("url-scheme", "")),
        ("# sdk-lint: allow url-scheme stale note", ("", "")),
        ("# sdk-lint: allow url-scheme: note", ("", "")),
        ("# sdk-lint: allow url-scheme- note", ("", "")),
        ("# see sdk-lint: allow url-scheme - why", ("", "")),
        ("# sdk-lint: url-scheme - why", ("", "")),
        ("# sdk-lint: allow", ("", "")),
        ("# api-version-literal: ok - old format", None),
    ],
)
def test_the_marker_format(comment: str, expected: tuple[str, str] | None) -> None:
    found = [(m.name, m.reason) for m in markers_in(f"x = 1  {comment}\n")]
    assert found == ([expected] if expected else [])


def test_one_comment_can_hold_two_markers() -> None:
    source = "x = 1  # sdk-lint: allow url-scheme - a  # sdk-lint: allow pinecone-host - b\n"
    assert markers_in(source) == [Marker(1, "url-scheme", "a"), Marker(1, "pinecone-host", "b")]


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


def test_a_table_entry_needs_a_reason_and_a_finding(tmp_path: Path) -> None:
    table = tmp_path / "t.py"
    table.write_text('TABLE = {\n    "kept": "why",\n    "bare": " ",\n    "gone": "why",\n}\n')
    remaining, problems = without_listed(
        table,
        {"kept": "why", "bare": " ", "gone": "why"},
        [("kept", "x.py:1  a"), ("bare", "x.py:2  b"), ("new", "x.py:3  c")],
    )
    assert remaining == ["x.py:3  c"]
    assert problems == [
        f"{table.resolve().as_posix()}:3  bare is exempt without a reason",
        f"{table.resolve().as_posix()}:4  gone is exempt but no longer breaks the rule",
    ]


def test_an_allowlist_line_is_a_name_and_a_reason() -> None:
    assert names_listed_in("# header\n\nupsert - vector operation\nA: b - x - y\nbare\n") == [
        ("upsert", "vector operation"),
        ("A: b", "x - y"),
        ("bare", ""),
    ]


@pytest.mark.parametrize("line", ["ping - an older name", "ping"])
def test_a_stale_allowlist_line_is_located(line: str, tmp_path: Path) -> None:
    allowlist = tmp_path / "names.txt"
    allowlist.write_text(f"# names\npings - another\nping: x - y\nIndex: ping - z\n\n{line}\n")
    _, (problem,) = without_listed(allowlist, {"ping": "an older name"}, [])
    assert problem.startswith(f"{allowlist.resolve().as_posix()}:6  ping is exempt")


def test_an_allowlist_line_can_name_one_class() -> None:
    text = "query - a\nIndex: ping - b\nGrpcIndex: pong - c\n"
    assert allowed_on("Index", ["Index", "GrpcIndex"], text) == {
        "query": "a",
        "Index: ping": "b",
    }


@pytest.mark.parametrize(
    ("reason", "findings", "problem"),
    [
        (" - b", [], "but no longer breaks the rule"),
        ("", [("ping", "x.py:1  a")], "without a reason"),
    ],
)
def test_a_bad_allowlist_line_is_located_by_its_class(
    reason: str, findings: list[tuple[str, str]], problem: str, tmp_path: Path
) -> None:
    allowlist = tmp_path / "names.txt"
    allowlist.write_text(f"Index: ping - a\nGrpcIndex: ping{reason}\n")
    allowed = allowed_on("GrpcIndex", ["Index", "GrpcIndex"], allowlist.read_text())
    assert without_listed(allowlist, allowed, findings, owner="GrpcIndex") == (
        [],
        [f"{allowlist.resolve().as_posix()}:2  GrpcIndex: ping is exempt on GrpcIndex {problem}"],
    )


def test_an_allowlist_line_for_an_unchecked_class_is_stale(tmp_path: Path) -> None:
    allowlist = tmp_path / "names.txt"
    allowlist.write_text("ping - a\nGrpcIndx: ping - b\n")
    allowed = allowed_on("Index", ["Index", "GrpcIndex"], allowlist.read_text())
    remaining, (problem,) = without_listed(allowlist, allowed, [("ping", "x.py:1  a")], "Index")
    assert remaining == []
    assert problem.startswith(f"{allowlist.resolve().as_posix()}:2  GrpcIndx: ping is exempt")
