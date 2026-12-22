"""A request value is sent as the caller wrote it, not checked against a list in the SDK.

``if region not in REGIONS: raise`` freezes the server's list at the version the caller
installed, so an older SDK refuses a value the server accepts. The check finds each ``if``
that raises when a value is not in a fixed list, in its own body, in its ``else`` or right
after it returns. A list is a literal, an UPPERCASE name, another name for either in the
same function or at module level, or ``get_args`` of a ``Literal``.

An option the SDK itself invented may have a list. It takes a trailing
``# sdk-lint: allow value-list - <reason>``. ``__getattr__`` looks up Python names and is
skipped. Other ways to close a list, such as
``Enum(value)``, are not covered.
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


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Every node of *scope*, except what is inside a function nested in it."""
    for child in ast.iter_child_nodes(scope):
        yield child
        if not isinstance(child, _FUNCTIONS):
            yield from _own_nodes(child)


def _lists_in(scope: ast.AST, outer: set[str]) -> set[str]:
    """Names that hold a fixed list in *scope*: its own, and those of *outer* it keeps."""
    lists: set[str] = set()
    other: set[str] = set()
    if isinstance(scope, _FUNCTIONS):
        other = {node.arg for node in ast.walk(scope.args) if isinstance(node, ast.arg)}
    for node in _own_nodes(scope):
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            (lists if _is_list(node.value, outer) else other).update(names)
    return (outer - other) | lists


def _comparisons(test: ast.expr, wanted: bool = True) -> Iterator[tuple[ast.Compare, bool]]:
    """Each ``in`` in *test*, and whether *test* holds because the value is in the list."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        yield from _comparisons(test.operand, not wanted)
    elif isinstance(test, ast.BoolOp):
        for value in test.values:
            yield from _comparisons(value, wanted)
    elif isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.In | ast.NotIn):
        yield test, wanted == isinstance(test.ops[0], ast.In)


def _raises(body: list[ast.stmt]) -> bool:
    return any(isinstance(node, ast.Raise) for stmt in body for node in ast.walk(stmt))


def _blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    for name in ("body", "orelse", "finalbody"):
        block = getattr(node, name, None)
        if isinstance(block, list):
            yield block


def _refuses_what_is_not_listed(node: ast.If, following: list[ast.stmt]) -> bool:
    """Whether a value missing from the list meets a ``raise`` with no other condition.

    That is a ``raise`` directly in the ``else``, or right after an ``if`` that returns.
    """
    if node.orelse:
        return any(isinstance(stmt, ast.Raise) for stmt in node.orelse)
    leaves = isinstance(node.body[-1], ast.Return | ast.Continue | ast.Break)
    return leaves and isinstance(next(iter(following), None), ast.Raise)


def find_value_lists(path: str, source: str) -> list[tuple[str, Finding]]:
    """The name of each value checked against a fixed list, and where."""
    found = []

    def check(node: ast.If, following: list[ast.stmt], lists: set[str]) -> None:
        for test, listed in _comparisons(node.test):
            if not _is_list(test.comparators[0], lists):
                continue
            refuses = _refuses_what_is_not_listed(node, following) if listed else _raises(node.body)
            if refuses:
                value, values = ast.unparse(test.left), ast.unparse(test.comparators[0])
                detail = f"{value} is refused unless it is in {values}"
                end = node.test.end_lineno or node.lineno
                found.append((value, Finding(path, node.lineno, detail, end)))

    def visit(scope: ast.AST, outer: set[str]) -> None:
        if getattr(scope, "name", None) == "__getattr__":
            return
        lists = _lists_in(scope, outer)
        for node in (scope, *_own_nodes(scope)):
            for block in _blocks(node) if node is scope or not isinstance(node, _FUNCTIONS) else ():
                for index, stmt in enumerate(block):
                    if isinstance(stmt, ast.If):
                        check(stmt, block[index + 1 :], lists)
            if node is not scope and isinstance(node, _FUNCTIONS):
                visit(node, lists)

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
        "if region not in get_args(Region):\n    raise ValueError(region)\n",
        "if region is not None and region not in REGIONS:\n    raise ValueError(region)\n",
        "if region in REGIONS:\n    pass\nelse:\n    raise ValueError(region)\n",
        "def f(region):\n    ok = {'us', 'eu'}\n    if region not in ok:\n        raise ValueError\n",
        "ok = frozenset({'us'})\nif region not in ok:\n    raise ValueError(region)\n",
        "ok: set[str] = {'us'}\nif region not in ok:\n    raise ValueError(region)\n",
        "ok = ('us',)\ndef f(region):\n    if region not in ok:\n        raise ValueError\n",
        "if not (region in REGIONS):\n    raise ValueError(region)\n",
        "def f(region):\n    if region in REGIONS:\n        return region\n    raise ValueError\n",
        "for region in regions:\n    if region in REGIONS:\n        continue\n    raise ValueError\n",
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
        "if op in UNARY:\n    pass\nelif bad:\n    raise ValueError(op)\n",
        "def f(op):\n    if op in UNARY:\n        return op\n    if bad:\n        raise ValueError\n",
        "if op in UNARY:\n    log(op)\nraise ValueError(op)\n",
        "def a():\n    names = ['x']\ndef b(k, names):\n    if k not in names:\n        raise KeyError\n",
        "def __getattr__(name):\n    if name in NAMES:\n        return 1\n    raise AttributeError\n",
        "names = ['x']\ndef b(k, names):\n    if k not in names:\n        raise KeyError(k)\n",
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
