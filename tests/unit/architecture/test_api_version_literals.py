"""API version strings come from ``pinecone/_internal/constants.py``.

A hard-coded ``"2026-10"`` in a test or helper has to be found and rewritten by
hand at every API version bump. Import the per-surface constant instead
(``DATA_PLANE_API_VERSION``, ``CONTROL_PLANE_API_VERSION`` and so on).

A literal that must stay (a historical version a test pins on purpose, a
version that has to differ from the current one) carries a trailing comment
with a reason, on a line from the literal's own line to the end of the
statement holding it (where a formatter leaves a trailing comment); for a
literal in the header of a compound statement, to the end of the header::

    client = HTTPClient(config, "2025-10")  # api-version-literal: ok - must differ from current

Exempt without a marker: the constants module, generated code, and
error-detail fixtures, i.e. values keyed by
``minimum_api_version`` or ``preview_api_version`` in a dict literal, passed as the ``minimum_api_version``/``preview_api_version`` keyword,
or compared with an attribute of that name.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.unit.architecture._rules import RULES, enforce

RULE = RULES["13"]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCANNED = ("pinecone", "tests")
CONSTANTS = REPO_ROOT / "pinecone" / "_internal" / "constants.py"
GENERATED = (REPO_ROOT / "pinecone" / "core" / "openapi",)

VERSION = re.compile(r"^20\d\d-(01|04|07|10)$")
MARKER = re.compile(r"#\s*api-version-literal:\s*ok\b(.*)$")
DETAIL_KEYS = frozenset({"minimum_api_version", "preview_api_version"})


def _sources() -> list[Path]:
    files = sorted(p for d in SCANNED for p in (REPO_ROOT / d).rglob("*.py"))
    return [p for p in files if p != CONSTANTS and not any(p.is_relative_to(g) for g in GENERATED)]


def _detail_fixture_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value in DETAIL_KEYS:
                    ids.add(id(value))
        elif isinstance(node, ast.keyword) and node.arg in DETAIL_KEYS:
            ids.add(id(node.value))
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(isinstance(o, ast.Attribute) and o.attr in DETAIL_KEYS for o in operands):
                ids.update(id(o) for o in operands)
    return ids


def _statement_ends(tree: ast.AST) -> dict[int, int]:
    """Map each constant to the last line of the innermost statement holding it.

    For a compound statement that is the last line of its header, before its body.
    """
    ends: dict[int, tuple[int, int]] = {}
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.stmt) or stmt.end_lineno is None:
            continue
        span = stmt.end_lineno - stmt.lineno
        body = getattr(stmt, "body", None)
        end = body[0].lineno - 1 if isinstance(body, list) and body else stmt.end_lineno
        for node in ast.walk(stmt):
            if isinstance(node, ast.Constant) and span < ends.get(id(node), (span + 1, 0))[0]:
                ends[id(node)] = (span, end)
    return {key: end for key, (_, end) in ends.items()}


def find_violations(source: str, label: str) -> tuple[list[str], list[str]]:
    """Return ``(violations, markers_without_reason)`` for one file's source."""
    tree = ast.parse(source)
    lines = source.splitlines()
    exempt = _detail_fixture_ids(tree)
    statement_end = _statement_ends(tree)
    violations: list[str] = []
    bare: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if not VERSION.match(node.value) or id(node) in exempt:
            continue
        where = f"{label}:{node.lineno}"
        window = lines[node.lineno - 1 : max(node.lineno, statement_end.get(id(node), node.lineno))]
        marker = next((m for m in map(MARKER.search, window) if m), None)
        if marker is None:
            violations.append(f"{where}  {node.value!r}")
        elif not marker.group(1).strip(" -:—()"):
            bare.append(where)
    return violations, bare


def test_api_version_literals_come_from_constants() -> None:
    violations: list[str] = []
    bare: list[str] = []
    for path in _sources():
        found, missing_reason = find_violations(path.read_text(), str(path.relative_to(REPO_ROOT)))
        violations += found
        bare += missing_reason
    enforce(
        RULE,
        [f"{violation} is a hard-coded API version" for violation in violations],
        change="import the version constant from pinecone/_internal/constants.py, the way "
        "pinecone/_client.py imports CONTROL_PLANE_API_VERSION",
        exemption="append `# api-version-literal: ok - <reason>` to the line",
        stale=[f"{line}  the api-version-literal marker needs a reason" for line in bare],
    )


def test_check_flags_a_hardcoded_header_version() -> None:
    src = 'headers = {"X-Pinecone-Api-Version": "2026-10"}\n'
    assert find_violations(src, "x.py") == (["x.py:1  '2026-10'"], [])


def test_check_flags_a_bare_marker() -> None:
    src = 'v = "2025-10"  # api-version-literal: ok\n'
    assert find_violations(src, "x.py") == ([], ["x.py:1"])


def test_check_accepts_a_marker_with_reason() -> None:
    src = 'v = "2025-10"  # api-version-literal: ok - pins the pre-bump header\n'
    assert find_violations(src, "x.py") == ([], [])


def test_check_accepts_a_marker_at_the_end_of_a_wrapped_statement() -> None:
    src = 'f(\n    "2025-10",\n    x,\n)  # api-version-literal: ok - must differ\n'
    assert find_violations(src, "x.py") == ([], [])


def test_check_ignores_dates_prose_and_error_details() -> None:
    src = '''
"""Docs naming 2027-04 and "2026-10" in prose."""
d = "2026-10-01"
q = "2026-11"
e = {"minimum_api_version": "2027-04", "preview_api_version": "2026-10"}
f(preview_api_version="2026-01")
assert err.minimum_api_version == "2027-04"
'''
    assert find_violations(src, "x.py") == ([], [])


def test_check_flags_a_version_keyed_api_version() -> None:
    src = 'snapshot = {"api_version": "2026-10"}\n'
    assert find_violations(src, "x.py") == (["x.py:1  '2026-10'"], [])


def test_check_limits_a_compound_header_marker_window_to_the_header() -> None:
    src = (
        "with f(\n"
        '    h="2025-10",\n'
        ") as c:\n"
        '    assert c.v == "2025-10"  # api-version-literal: ok - must differ\n'
    )
    assert find_violations(src, "x.py") == (["x.py:2  '2025-10'"], [])


def test_check_accepts_a_marker_on_a_compound_header() -> None:
    src = 'with f(\n    h="2025-10",\n) as c:  # api-version-literal: ok - must differ\n    pass\n'
    assert find_violations(src, "x.py") == ([], [])
