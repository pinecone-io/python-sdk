"""A request value is sent as the caller wrote it, not checked against a list in the SDK.

``if region not in REGIONS: raise`` freezes the server's list at the version the caller
installed, so an older SDK refuses a value the server accepts. The check finds each ``if``
whose test has ``x not in <list>`` and whose body raises. A list is a literal, an UPPERCASE
name, or another name for either in the same function or at module level.

An option the SDK itself invented may have a list. It takes a trailing
``# sdk-lint: allow value-list - <reason>``.

Not covered: an ``if x in LIST`` that returns or has an ``else`` that raises,
``get_args(...)``, ``Enum(value)``, dict keys, and a list held in an attribute with a
lowercase name.
"""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import (
    Finding,
    files_read_for,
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


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _is_list(node: ast.AST, lists: set[str]) -> bool:
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return bool(node.elts)
    if isinstance(node, ast.Name):
        return node.id.isupper() or node.id in lists
    if isinstance(node, ast.Attribute):
        return node.attr.isupper()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        wraps = node.func.id in ("frozenset", "list", "set", "sorted", "tuple")
        return wraps and any(_is_list(argument, lists) for argument in node.args)
    return False


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Every node of *scope*, except what is inside a function nested in it."""
    for child in ast.iter_child_nodes(scope):
        yield child
        if not isinstance(child, _FUNCTIONS):
            yield from _own_nodes(child)


def _lists_in(scope: ast.AST, outer: set[str]) -> set[str]:
    """Names that hold a fixed list in *scope*: its own, and those of *outer* it keeps."""
    own: set[str] = set()
    if isinstance(scope, _FUNCTIONS):
        own = {node.arg for node in ast.walk(scope.args) if isinstance(node, ast.arg)}
    assigned: list[tuple[set[str], ast.expr]] = []
    for node in _own_nodes(scope):
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            assigned.append((names, node.value))
            own |= names
    lists = outer - own
    while more := {n for names, value in assigned if _is_list(value, lists) for n in names} - lists:
        lists |= more
    return lists


def _refusals(test: ast.expr) -> Iterator[ast.Compare]:
    """Each ``x not in y`` that *test* is, or joins with ``and`` or ``or``."""
    if isinstance(test, ast.BoolOp):
        for value in test.values:
            yield from _refusals(value)
    elif isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.NotIn):
        yield test


def _is_type_call(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "type"


def _raises(body: list[ast.stmt]) -> bool:
    return any(isinstance(node, ast.Raise) for stmt in body for node in ast.walk(stmt))


def find_value_lists(path: str, source: str) -> list[tuple[str, Finding]]:
    """The name of each value checked against a fixed list, and where."""
    found = []

    def visit(scope: ast.AST, outer: set[str]) -> None:
        lists = _lists_in(scope, outer)
        for node in _own_nodes(scope):
            if isinstance(node, _FUNCTIONS):
                visit(node, lists)
            elif isinstance(node, ast.If) and _raises(node.body):
                for test in _refusals(node.test):
                    if _is_type_call(test.left) or not _is_list(test.comparators[0], lists):
                        continue
                    value, values = ast.unparse(test.left), ast.unparse(test.comparators[0])
                    detail = f"{value} is refused unless it is in {values}"
                    end = node.test.end_lineno or node.lineno
                    found.append((value, Finding(path, node.lineno, detail, end)))

    visit(ast.parse(source), set())
    return found


def unexcused(path: str, source: str) -> tuple[list[tuple[str, str]], list[str]]:
    """``(path value, text)`` for each list no marker excuses, and the marker problems."""
    found = find_value_lists(path, source)
    left, problems = without_marked("value-list", path, source, [finding for _, finding in found])
    return [(f"{path} {value}", str(f)) for value, f in found if f in left], problems


def test_request_values_are_not_checked_against_a_fixed_list() -> None:
    files = files_read_for("value-list")
    assert len(files) > 100
    found: list[tuple[str, str]] = []
    marker_problems: list[str] = []
    for file in files:
        path = file.relative_to(REPO_ROOT).as_posix()
        left, problems = unexcused(path, file.read_text(encoding="utf-8"))
        found += left
        marker_problems += problems
    violations, stale = without_listed(
        Path(__file__),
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
        "if region not in (1, 2):\n    raise ValueError(region)\n",
        "if region not in (Region.US, Region.EU):\n    raise ValueError(region)\n",
        "if region not in (None, *REGIONS):\n    raise ValueError(region)\n",
        "if region not in (*REGIONS,):\n    raise ValueError(region)\n",
        "if region is not None and region not in REGIONS:\n    raise ValueError(region)\n",
        "def f(region):\n    ok = {'us', 'eu'}\n    if region not in ok:\n        raise ValueError\n",
        "ok = frozenset({'us'})\nif region not in ok:\n    raise ValueError(region)\n",
        "ok: set[str] = {'us'}\nif region not in ok:\n    raise ValueError(region)\n",
        "ok = ('us',)\ndef f(region):\n    if region not in ok:\n        raise ValueError\n",
        "ok = ('us',)\nalso = ok\nif region not in also:\n    raise ValueError(region)\n",
        "def f(region):\n    ok = ['us']\n    b = ok\n    c = b\n    if region not in c:\n        raise X\n",
        "try:\n    x()\nexcept KeyError:\n    if region not in REGIONS:\n        raise\n",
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
        "def a():\n    names = ['x']\ndef b(k, names):\n    if k not in names:\n        raise KeyError\n",
        "names = ['x']\ndef b(k, names):\n    if k not in names:\n        raise KeyError(k)\n",
        "names = ['x']\ndef b(k, names):\n    n = names\n    if k not in n:\n        raise KeyError\n",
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
