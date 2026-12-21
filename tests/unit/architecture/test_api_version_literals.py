"""API version strings come from ``pinecone/_internal/constants.py``.

A hard-coded ``"2026-10"`` in a test or helper has to be found and rewritten by
hand at every API version bump. Import the per-surface constant instead
(``DATA_PLANE_API_VERSION``, ``CONTROL_PLANE_API_VERSION`` and so on).

A literal that must stay (a historical version a test pins on purpose, a
version that has to differ from the current one) carries a trailing comment
with a reason, on a line from the literal's own line to the end of the
statement holding it (where a formatter leaves a trailing comment); for a
literal in the header of a compound statement, to the end of the header::

    client = HTTPClient(config, "2025-10")  # sdk-lint: allow api-version-literal - must differ from current

Exempt without a marker: the constants module, and
error-detail fixtures, i.e. values keyed by
``minimum_api_version`` or ``preview_api_version`` in a dict literal, passed as the ``minimum_api_version``/``preview_api_version`` keyword,
or compared with an attribute of that name.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.unit.architecture._exemptions import Finding, how_to_mark, without_marked
from tests.unit.architecture._rules import RULES, enforce

RULE = RULES["13"]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCANNED = ("pinecone", "tests")
CONSTANTS = Path("pinecone/_internal/constants.py")

VERSION = re.compile(r"^20\d\d-(01|04|07|10)$")
DETAIL_KEYS = frozenset({"minimum_api_version", "preview_api_version"})


def _sources(root: Path) -> list[Path]:
    files = sorted(p for d in SCANNED for p in (root / d).rglob("*.py"))
    return [p for p in files if p != root / CONSTANTS]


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


def find_violations(source: str, label: str) -> tuple[list[Finding], list[str]]:
    """Each version literal no marker excuses, and what is wrong with the markers."""
    tree = ast.parse(source)
    exempt = _detail_fixture_ids(tree)
    statement_end = _statement_ends(tree)
    found = [
        Finding(label, node.lineno, repr(node.value), statement_end.get(id(node), node.lineno))
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and VERSION.match(node.value)
        and id(node) not in exempt
    ]
    return without_marked("api-version-literal", label, source, found)


def check_tree(root: Path) -> tuple[list[Finding], list[str]]:
    """Each version literal under *root* no marker excuses, and problems with markers."""
    violations: list[Finding] = []
    marker_problems: list[str] = []
    for path in _sources(root):
        found, problems = find_violations(path.read_text(), path.relative_to(root).as_posix())
        violations += found
        marker_problems += problems
    return violations, marker_problems


def test_api_version_literals_come_from_constants() -> None:
    violations, marker_problems = check_tree(REPO_ROOT)
    assert len(_sources(REPO_ROOT)) > 500
    enforce(
        RULE,
        [f"{violation} is a hard-coded API version" for violation in violations],
        change="import the version constant from pinecone/_internal/constants.py, the way "
        "pinecone/_client.py imports CONTROL_PLANE_API_VERSION",
        exemption=how_to_mark("api-version-literal"),
        stale=marker_problems,
    )


def _check(source: str) -> list[str]:
    found, problems = find_violations(source, "x.py")
    return [str(finding) for finding in found] + problems


def test_check_flags_a_hardcoded_header_version() -> None:
    src = 'headers = {"X-Pinecone-Api-Version": "2026-10"}\n'
    assert _check(src) == ["x.py:1  '2026-10'"]


def test_check_flags_a_bare_marker() -> None:
    src = 'v = "2025-10"  # sdk-lint: allow api-version-literal\n'
    assert _check(src) == ["x.py:1  this api-version-literal marker has no reason"]


def test_check_accepts_a_marker_with_reason() -> None:
    src = 'v = "2025-10"  # sdk-lint: allow api-version-literal - pins the pre-bump header\n'
    assert _check(src) == []


def test_check_accepts_a_marker_at_the_end_of_a_wrapped_statement() -> None:
    src = 'f(\n    "2025-10",\n    x,\n)  # sdk-lint: allow api-version-literal - must differ\n'
    assert _check(src) == []


def test_check_ignores_dates_prose_and_error_details() -> None:
    src = '''
"""Docs naming 2027-04 and "2026-10" in prose."""
d = "2026-10-01"
q = "2026-11"
e = {"minimum_api_version": "2027-04", "preview_api_version": "2026-10"}
f(preview_api_version="2026-01")
assert err.minimum_api_version == "2027-04"
'''
    assert _check(src) == []


def test_check_flags_a_version_keyed_api_version() -> None:
    src = 'snapshot = {"api_version": "2026-10"}\n'
    assert _check(src) == ["x.py:1  '2026-10'"]


def test_check_limits_a_compound_header_marker_window_to_the_header() -> None:
    src = (
        "with f(\n"
        '    h="2025-10",\n'
        ") as c:\n"
        '    assert c.v == "2025-10"  # sdk-lint: allow api-version-literal - must differ\n'
    )
    assert _check(src) == ["x.py:2  '2025-10'"]


def test_check_accepts_a_marker_on_a_compound_header() -> None:
    src = 'with f(\n    h="2025-10",\n) as c:  # sdk-lint: allow api-version-literal - must differ\n    pass\n'
    assert _check(src) == []


def test_check_flags_a_marker_that_excuses_nothing() -> None:
    src = "v = 1  # sdk-lint: allow api-version-literal - left over\n"
    assert _check(src) == ["x.py:1  this api-version-literal marker excuses nothing"]


def test_check_reads_every_file_but_the_constants_module(tmp_path: Path) -> None:
    source = 'API_VERSION = "2026-10"\n'
    for name in ("pinecone/core/openapi/db_data/models.py", str(CONSTANTS)):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(source)
    violations, _ = check_tree(tmp_path)
    assert [str(v) for v in violations] == ["pinecone/core/openapi/db_data/models.py:1  '2026-10'"]
