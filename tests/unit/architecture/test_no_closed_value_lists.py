"""A request value is sent as the caller wrote it, not checked against a list in the SDK.

``if region not in REGIONS: raise`` freezes the server's list at the version the caller
installed, so an older SDK refuses a value the server accepts. The check finds each ``if``
that compares a value with a fixed list and raises when it is not there. A list is a
literal, an UPPERCASE name, a local name for either, or ``get_args`` of a ``Literal``.

An option the SDK itself invented may have a list. It takes a trailing
``# sdk-lint: allow value-list - <reason>``. Other ways to close a list, such as
``Enum(value)``, are not covered.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import (
    Finding,
    how_to_mark,
    without_listed,
    without_marked,
)
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce

RULE = RULES["6"]

KNOWN_VIOLATIONS = {
    "pinecone/models/backups/schedules.py frequency": "the server owns this list, and the "
    "SDK's copy of it is due to go",
}


def _is_list(node: ast.AST, lists: set[str]) -> bool:
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return any(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts)
    if isinstance(node, ast.Name):
        return node.id.isupper() or node.id in lists
    if isinstance(node, ast.Attribute):
        return node.attr.isupper()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "get_args":
            return True
        wraps = node.func.id in ("frozenset", "list", "set", "sorted", "tuple")
        return wraps and any(_is_list(argument, lists) for argument in node.args)
    return False


def _local_lists(tree: ast.AST) -> set[str]:
    """Names assigned a fixed list anywhere in the file."""
    return {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and _is_list(node.value, set())
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _raises(body: list[ast.stmt]) -> bool:
    return any(isinstance(node, ast.Raise) for stmt in body for node in ast.walk(stmt))


def find_value_lists(path: str, source: str) -> list[tuple[str, Finding]]:
    """The name of each value checked against a fixed list, and where."""
    tree = ast.parse(source)
    lists = _local_lists(tree)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        for test in ast.walk(node.test):
            if not isinstance(test, ast.Compare) or not _is_list(test.comparators[0], lists):
                continue
            refused = {ast.NotIn: node.body, ast.In: node.orelse}.get(type(test.ops[0]), [])
            if _raises(refused):
                value, listed = ast.unparse(test.left), ast.unparse(test.comparators[0])
                detail = f"{value} is refused unless it is in {listed}"
                end = node.test.end_lineno or node.lineno
                found.append((value, Finding(path, node.lineno, detail, end)))
    return found


def unexcused(path: str, source: str) -> tuple[list[tuple[str, str]], list[str]]:
    """``(path value, text)`` for each list no marker excuses, and the marker problems."""
    found = find_value_lists(path, source)
    left, problems = without_marked("value-list", path, source, [finding for _, finding in found])
    return [(f"{path} {value}", str(f)) for value, f in found if f in left], problems


def test_request_values_are_not_checked_against_a_fixed_list() -> None:
    files = sorted((REPO_ROOT / "pinecone").rglob("*.py"))
    assert len(files) > 100
    found: list[tuple[str, str]] = []
    marker_problems: list[str] = []
    for file in files:
        path = file.relative_to(REPO_ROOT).as_posix()
        left, problems = unexcused(path, file.read_text(encoding="utf-8"))
        found += left
        marker_problems += problems
    violations, stale = without_listed(
        f"{Path(__file__).relative_to(REPO_ROOT).as_posix()} KNOWN_VIOLATIONS",
        KNOWN_VIOLATIONS,
        found,
    )
    enforce(
        RULE,
        violations,
        change="send the value as the caller wrote it and let the server answer, the way "
        "Indexes.create sends a region",
        exemption="for an option the SDK invented, " + how_to_mark("value-list"),
        stale=[*marker_problems, *stale],
    )


@pytest.mark.parametrize(
    "source",
    [
        "if region not in REGIONS:\n    raise ValueError(region)\n",
        "if region not in constants.REGIONS:\n    raise ValueError(region)\n",
        "if region not in ('us', 'eu'):\n    raise ValueError(region)\n",
        "if region not in ['us', 'eu']:\n    raise ValueError(region)\n",
        "if region not in {'us', 'eu'}:\n    raise ValueError(region)\n",
        "if region not in get_args(Region):\n    raise ValueError(region)\n",
        "if region is not None and region not in REGIONS:\n    raise ValueError(region)\n",
        "if region in REGIONS:\n    pass\nelse:\n    raise ValueError(region)\n",
        "def f(region):\n    ok = {'us', 'eu'}\n    if region not in ok:\n        raise ValueError\n",
        "ok = frozenset({'us'})\nif region not in ok:\n    raise ValueError(region)\n",
    ],
)
def test_check_flags_each_kind_of_list(source: str) -> None:
    ((name, text),), _ = unexcused("example.py", source)
    assert name == "example.py region"
    assert "region is refused unless it is in " in text


@pytest.mark.parametrize(
    "source",
    [
        "if region not in REGIONS:\n    log(region)\n",
        "if 'type' not in field:\n    raise ValueError(field)\n",
        "if type(weight) not in (int, float):\n    raise TypeError(weight)\n",
        "if key not in self.__struct_fields__:\n    raise KeyError(key)\n",
        "if mode not in MODES:  # sdk-lint: allow value-list - an SDK option\n    raise ValueError\n",
    ],
)
def test_check_accepts(source: str) -> None:
    assert unexcused("example.py", source) == ([], [])


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("x = 1  # sdk-lint: allow value-list - no list here\n", "excuses nothing"),
        (
            textwrap.dedent("""\
                if mode not in MODES:  # sdk-lint: allow value-list
                    raise ValueError(mode)
            """),
            "has no reason",
        ),
    ],
)
def test_check_flags_a_marker_that_is_stale_or_has_no_reason(source: str, problem: str) -> None:
    _, (text,) = unexcused("example.py", source)
    assert problem in text
