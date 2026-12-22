"""Library code under ``pinecone/`` raises the SDK's exception classes, not bare builtins.

``except PineconeError`` is the documented way to catch every SDK failure, so a
bare ``raise ValueError(...)`` in library code escapes it. Review kept catching
these one at a time (``frozenset()`` raising ``TypeError`` on py#934, among
others); this scan catches the next one.

The scan is over the AST: it looks at every ``raise`` whose exception is a
builtin class named directly, called or not. Re-raising (``raise``, ``raise
exc``) and raising an SDK class are fine. Three builtins are exempt where a
Python protocol requires them. The protocol fixes the type, so a Pinecone class
there would break it, and the sites are numerous (model attribute access,
module ``__getattr__`` shims), so a hatch comment on each would be noise:

* ``AttributeError`` in ``__getattr__``, ``__getattribute__``, ``__setattr__``,
  ``__delattr__`` and ``@property`` getters, because ``hasattr``,
  ``getattr(obj, name, default)``, ``copy`` and ``pickle`` treat exactly
  ``AttributeError`` as "no such attribute".
* ``KeyError`` in ``__getitem__``, ``__setitem__``, ``__delitem__`` and
  ``__missing__``, because ``Mapping.get``, ``in`` and ``dict`` subclasses
  treat exactly ``KeyError`` as "no such key".
* ``NotImplementedError`` in a method decorated ``@abstractmethod``, the
  standard signal that a subclass must override it. Any other
  ``NotImplementedError`` can reach a user and is flagged.

Anything else that must stay a builtin, because callers may already catch that
builtin and no Pinecone subclass of it exists (``COMPATIBLE_REPLACEMENT`` lists
the ones that do), takes a trailing
``# sdk-lint: allow raise-builtin - <reason>`` marker on a line of the ``raise`` statement.
"""

from __future__ import annotations

import ast
import builtins
import textwrap
from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import (
    Finding,
    files_read_for,
    how_to_mark,
    without_marked,
)
from tests.unit.architecture._rules import RULES, enforce

RULE = RULES["7"]

REPO_ROOT = Path(__file__).resolve().parents[3]

_NOT_ERRORS = frozenset({"StopIteration", "StopAsyncIteration", "GeneratorExit"})

BUILTIN_EXCEPTIONS = frozenset(
    name
    for name, obj in vars(builtins).items()
    if isinstance(obj, type)
    and issubclass(obj, BaseException)
    and not issubclass(obj, Warning)
    and name not in _NOT_ERRORS
)

# Pinecone classes that subclass the builtin, so swapping keeps ``except <builtin>`` working.
COMPATIBLE_REPLACEMENT = {
    "ValueError": "PineconeValueError",
    "TypeError": "PineconeTypeError",
    "TimeoutError": "PineconeTimeoutError",
    "RuntimeError": "PineconeRuntimeError",
}

_PROTOCOL_METHODS = {
    "AttributeError": frozenset({"__getattr__", "__getattribute__", "__setattr__", "__delattr__"}),
    "KeyError": frozenset({"__getitem__", "__setitem__", "__delitem__", "__missing__"}),
}

_FunctionNode = (ast.FunctionDef, ast.AsyncFunctionDef)


def _decorator_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names = set()
    for decorator in func.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def _protocol_allows(name: str, func: ast.FunctionDef | ast.AsyncFunctionDef | None) -> bool:
    if func is None:
        return False
    if func.name in _PROTOCOL_METHODS.get(name, ()):
        return True
    if name == "AttributeError" and _decorator_names(func) & {"property", "cached_property"}:
        return True
    return name == "NotImplementedError" and "abstractmethod" in _decorator_names(func)


def _advice(name: str) -> str:
    replacement = COMPATIBLE_REPLACEMENT.get(name)
    if replacement:
        return (
            f"raise {replacement} from pinecone.errors.exceptions instead; it subclasses "
            f"{name}, so existing `except {name}` handlers still catch it"
        )
    return (
        f"no Pinecone class subclasses {name}: raise a PineconeError subclass from "
        f"pinecone.errors.exceptions if callers cannot depend on catching {name}, "
        f"otherwise it needs an exemption"
    )


def find_violations(source: str, path: str) -> tuple[list[Finding], list[str]]:
    """Each offending ``raise`` in *source*, and what is wrong with its markers."""
    found: list[Finding] = []

    def visit(node: ast.AST, func: ast.FunctionDef | ast.AsyncFunctionDef | None) -> None:
        for child in ast.iter_child_nodes(node):
            enclosing = child if isinstance(child, _FunctionNode) else func
            if isinstance(child, ast.Raise) and child.exc is not None:
                check(child, func)
            visit(child, enclosing)

    def check(raise_node: ast.Raise, func: ast.FunctionDef | ast.AsyncFunctionDef | None) -> None:
        exc = raise_node.exc
        target = exc.func if isinstance(exc, ast.Call) else exc
        if not isinstance(target, ast.Name) or target.id not in BUILTIN_EXCEPTIONS:
            return
        if not _protocol_allows(target.id, func):
            detail = f"raise {target.id}: {_advice(target.id)}"
            end = raise_node.end_lineno or raise_node.lineno
            found.append(Finding(path, raise_node.lineno, detail, end))

    visit(ast.parse(source), None)
    return without_marked("raise-builtin", path, source, found)


def test_library_raises_pinecone_exception_classes() -> None:
    files = files_read_for("raise-builtin")
    assert len(files) > 100, f"scanned only {len(files)} files"
    violations: list[str] = []
    marker_problems: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        found, problems = find_violations(path.read_text(encoding="utf-8"), rel)
        violations += map(str, found)
        marker_problems += problems
    enforce(
        RULE,
        violations,
        change="raise the class each line names, or one that subclasses the builtin callers catch, "
        "the way PineconeValueError does",
        exemption=how_to_mark("raise-builtin"),
        stale=marker_problems,
    )


def _check(source: str) -> list[str]:
    found, problems = find_violations(textwrap.dedent(source), "example.py")
    return [str(finding) for finding in found] + problems


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("raise ValueError('bad')\n", "raise PineconeValueError"),
        ("raise TypeError\n", "raise PineconeTypeError"),
        ("raise TimeoutError('slow') from None\n", "raise PineconeTimeoutError"),
        ("raise RuntimeError('x')\n", "raise PineconeRuntimeError"),
        ("raise Exception('x')\n", "no Pinecone class subclasses Exception"),
        ("def f():\n    raise KeyError('k')\n", "no Pinecone class subclasses KeyError"),
        ("def f():\n    raise AttributeError('a')\n", "subclasses AttributeError"),
        ("def f():\n    x = 1\n    raise NotImplementedError\n", "NotImplementedError"),
        (
            "class C:\n    def m(self):\n        '''Override me.'''\n"
            "        raise NotImplementedError\n",
            "no Pinecone class subclasses NotImplementedError",
        ),
        (
            "class C:\n    def __getattr__(self, n):\n        def g():\n"
            "            raise AttributeError(n)\n        return g\n",
            "AttributeError",
        ),
    ],
)
def test_flags_builtin_raise(source: str, expected: str) -> None:
    violations = _check(source)
    assert len(violations) == 1, violations
    assert expected in violations[0]


@pytest.mark.parametrize(
    "source",
    [
        "raise\n",
        "try:\n    pass\nexcept ValueError as exc:\n    raise exc\n",
        "raise PineconeValueError('bad') from exc\n",
        "raise errors.PineconeTypeError('bad')\n",
        "raise StopIteration\n",
        "class C:\n    def __getattr__(self, name):\n        raise AttributeError(name)\n",
        "def __getattr__(name):\n    raise AttributeError(name)\n",
        "class C:\n    @property\n    def p(self):\n        raise AttributeError('p')\n",
        "class C:\n    def __getitem__(self, key):\n        raise KeyError(key)\n",
        "class C:\n    def __missing__(self, key):\n        raise KeyError(key)\n",
        "class C:\n    @abstractmethod\n    def m(self):\n        x = 1\n"
        "        raise NotImplementedError\n",
        "raise KeyError('x')  # sdk-lint: allow raise-builtin - callers catch KeyError\n",
        "raise KeyError(  # sdk-lint: allow raise-builtin - callers catch KeyError\n    'x'\n)\n",
        "raise KeyError(\n    'x'\n)  # sdk-lint: allow raise-builtin - callers catch KeyError\n",
    ],
)
def test_allows(source: str) -> None:
    assert _check(source) == []


def test_a_marker_needs_a_reason() -> None:
    violations = _check("raise KeyError('x')  # sdk-lint: allow raise-builtin\n")
    assert violations == ["example.py:1  this raise-builtin marker has no reason"]


def test_a_marker_must_sit_on_a_builtin_raise() -> None:
    violations = _check("x = 1  # sdk-lint: allow raise-builtin - not a raise\n")
    assert violations == ["example.py:1  this raise-builtin marker excuses nothing"]


def test_a_marker_in_a_string_is_not_a_marker() -> None:
    violations = _check("raise KeyError('# sdk-lint: allow raise-builtin - inside the message')\n")
    assert len(violations) == 1
    assert "no Pinecone class subclasses KeyError" in violations[0]
