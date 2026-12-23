"""A method kept under an old name calls its replacement and does nothing else.

Logic in such a method becomes a second implementation that drifts from the first. The
names come from the two allowlists, ``index_client_methods.txt`` and
``pinecone_client_methods.txt``, without the vector and lifecycle methods. The body of each
one is a single call, optionally after one call that validates the arguments. It has no
branch, no ``or``, no dict literal, no ``.value`` and no request of its own. The mapping of
old arguments lives in ``pinecone/_internal/legacy_index_translation.py``,
``index_migration.py`` and ``kwargs_aliases.py``.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from pinecone import AsyncIndex, AsyncPinecone, Index, Pinecone
from pinecone.grpc import GrpcIndex, PineconeGRPC
from tests.unit.architecture._exemptions import allowed_on, without_listed
from tests.unit.architecture._rules import RULES, enforce, where
from tests.unit.architecture.test_client_shape import LIFECYCLE_METHODS, VECTOR_METHODS

RULE = RULES["9"]

HERE = Path(__file__).parent
CLASSES = {
    Pinecone: "pinecone_client_methods.txt",
    AsyncPinecone: "pinecone_client_methods.txt",
    PineconeGRPC: "pinecone_client_methods.txt",
    Index: "index_client_methods.txt",
    AsyncIndex: "index_client_methods.txt",
    GrpcIndex: "index_client_methods.txt",
}

_RESTORE = "restore from a backup, not yet on a resource"
_IMPORT = "bulk import, not yet on a resource"
_CLIENT = "builds a client, so there is no replacement to call"
EXEMPT = {
    "Pinecone.index": _CLIENT,
    "Pinecone.IndexAsyncio": _CLIENT,
    "Pinecone.create_index_from_backup": _RESTORE,
    "AsyncPinecone.index": _CLIENT,
    "AsyncPinecone.IndexAsyncio": _CLIENT,
    "AsyncPinecone.create_index_from_backup": _RESTORE,
    "Index.cancel_import": _IMPORT,
    "Index.describe_import": _IMPORT,
    "Index.list_imports": _IMPORT,
    "Index.list_imports_paginated": _IMPORT,
    "Index.start_import": _IMPORT,
    "AsyncIndex.cancel_import": _IMPORT,
    "AsyncIndex.describe_import": _IMPORT,
    "AsyncIndex.list_imports": _IMPORT,
    "AsyncIndex.list_imports_paginated": _IMPORT,
    "AsyncIndex.start_import": _IMPORT,
    "GrpcIndex.cancel_import": _IMPORT,
    "GrpcIndex.describe_import": _IMPORT,
    "GrpcIndex.list_imports": _IMPORT,
    "GrpcIndex.list_imports_paginated": _IMPORT,
    "GrpcIndex.start_import": _IMPORT,
}

LOGIC: dict[type[ast.AST], str] = {
    ast.If: "a branch",
    ast.IfExp: "a branch",
    ast.Match: "a branch",
    ast.BoolOp: "a branch",
    ast.Try: "a try block",
    ast.While: "a loop",
    ast.For: "a loop",
    ast.Dict: "a dict literal",
    ast.DictComp: "a dict literal",
}


def forwarding_methods(cls: type, allowlist: str) -> dict[str, Callable[..., Any]]:
    """Each method *allowlist* permits on *cls* that is not a vector or lifecycle method."""
    return {
        name: inspect.unwrap(getattr(cls, name))
        for entry in allowed_on(cls.__name__, [c.__name__ for c in CLASSES], allowlist)
        for name in [entry.rpartition(":")[2].strip()]
        if name.removesuffix("_async") not in VECTOR_METHODS | LIFECYCLE_METHODS
    }


def _body(func: Callable[..., Any]) -> list[ast.stmt]:
    definition = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]
    assert isinstance(definition, ast.FunctionDef | ast.AsyncFunctionDef)
    return definition.body[1:] if ast.get_docstring(definition) else definition.body


def _is_call(node: ast.expr | None) -> bool:
    return isinstance(node.value if isinstance(node, ast.Await) else node, ast.Call)


def _passes_items_on(stmt: ast.stmt) -> bool:
    """Whether *stmt* is ``async for x in call: yield x``, the async ``yield from``."""
    return (
        isinstance(stmt, ast.AsyncFor)
        and _is_call(stmt.iter)
        and [ast.unparse(inner) for inner in stmt.body] == [f"yield {ast.unparse(stmt.target)}"]
    )


def logic_in(func: Callable[..., Any]) -> Iterator[tuple[int, str]]:
    """Everything in *func* beyond one forwarding call, with its line within the source."""
    body = _body(func)
    for stmt in body:
        for node in ast.walk(stmt):
            if type(node) in LOGIC and isinstance(node, ast.expr | ast.stmt):
                yield node.lineno, f"has {LOGIC[type(node)]}"
            elif isinstance(node, ast.Attribute) and node.attr == "value":
                yield node.lineno, "resolves an enum by hand via .value"
            elif isinstance(node, ast.Attribute) and node.attr in ("_http", "_channel"):
                yield node.lineno, "sends its own request"
    *before, last = body
    value = getattr(last, "value", None)
    if isinstance(value, ast.YieldFrom):
        value = value.value
    forwards = isinstance(last, ast.Return | ast.Expr) and _is_call(value)
    if not forwards and not _passes_items_on(last):
        yield last.lineno, "does not end in one call"
    if len(before) > 1 or any(not isinstance(s, ast.Expr) or not _is_call(s.value) for s in before):
        yield before[0].lineno, "does more before the call than validate its arguments"


def findings(func: Callable[..., Any]) -> Iterator[tuple[str, str]]:
    path, start = where(func).rsplit(":", 1)
    for line, problem in logic_in(func):
        yield func.__qualname__, f"{path}:{int(start) + line - 1}  {func.__qualname__} {problem}"


def test_old_names_only_forward() -> None:
    found = [
        finding
        for cls, file in CLASSES.items()
        for func in forwarding_methods(cls, (HERE / file).read_text("utf-8")).values()
        for finding in findings(func)
    ]
    violations, stale = without_listed(Path(__file__), EXEMPT, found)
    enforce(
        RULE,
        dict.fromkeys(violations),
        change="move the logic into the replacement method or a helper in pinecone/_internal, "
        "and leave one call behind, the way Pinecone.delete_index does",
        exemption="add `Class.method` and a reason to EXEMPT in this file",
        stale=stale,
    )


def test_the_names_come_from_the_allowlists() -> None:
    names = {
        cls.__name__: set(forwarding_methods(cls, (HERE / file).read_text("utf-8")))
        for cls, file in CLASSES.items()
    }
    assert {"create_index", "delete_index", "has_index", "Index"} <= names["Pinecone"]
    assert {"describe_namespace", "start_import"} <= names["AsyncIndex"]
    assert all("search_records" in names[cls] for cls in ("Index", "AsyncIndex", "GrpcIndex"))
    assert not {"query", "query_async", "close"} & names["GrpcIndex"]
    assert "delete_index" in forwarding_methods(Pinecone, "delete_index - an older name\n")


class _Old:
    _http: Any = None
    things: Any = None

    def forwards(self, name: str) -> Any:
        """Old."""
        return self.things.get(name)

    def forwards_after_a_check(self, name: str) -> Any:
        _reject(name)
        return self.things.get(name)

    def forwards_without_a_result(self, name: str) -> None:
        self.things.delete(name)

    def yields_from(self) -> Iterator[Any]:
        yield from self.things.list()

    async def yields_each(self) -> Any:
        async for thing in self.things.list():
            yield thing

    async def awaits(self, name: str) -> Any:
        return await self.things.get(name)

    def branches(self, name: str) -> Any:
        if name:
            return self.things.get(name)
        return self.things.list()

    def picks(self, name: str) -> Any:
        return self.things.get(name) if name else self.things.list()

    def defaults(self, name: str) -> Any:
        return self.things.get(name or "x")

    def tries(self, name: str) -> Any:
        try:
            return self.things.get(name)
        except KeyError:
            return None

    def builds(self, name: str) -> Any:
        return self.things.get({"name": name})

    def resolves(self, name: Any) -> Any:
        return self.things.get(name.value)

    def sends(self, name: str) -> Any:
        return self._http.get(name)

    def assigns(self, name: str) -> Any:
        thing = self.things.get(name)
        return thing  # noqa: RET504

    async def filters(self) -> Any:
        async for thing in self.things.list():
            yield thing.name


class _Fixed:
    things: Any = None

    def create_index_from_backup(self, name: str) -> Any:
        return self.things.get(name)


class _Broken:
    _http: Any = None

    def create_index_from_backup(self, name: str) -> Any:
        return self._http.get(name)


def _reject(name: str) -> None:
    """Stands in for a validation helper."""


@pytest.mark.parametrize(
    "name",
    [
        "forwards",
        "forwards_after_a_check",
        "forwards_without_a_result",
        "yields_from",
        "yields_each",
        "awaits",
    ],
)
def test_check_accepts_a_forward(name: str) -> None:
    assert list(findings(getattr(_Old, name))) == []


@pytest.mark.parametrize(
    ("name", "problem"),
    [
        ("branches", "has a branch"),
        ("picks", "has a branch"),
        ("defaults", "has a branch"),
        ("tries", "has a try block"),
        ("builds", "has a dict literal"),
        ("resolves", "resolves an enum by hand"),
        ("sends", "sends its own request"),
        ("assigns", "does not end in one call"),
        ("filters", "does not end in one call"),
    ],
)
def test_check_flags_logic(name: str, problem: str) -> None:
    assert any(problem in text for _, text in findings(getattr(_Old, name)))


def test_an_exemption_covers_only_the_class_it_names() -> None:
    found = findings(_Broken.create_index_from_backup)
    (violation,), _ = without_listed(Path(__file__), EXEMPT, found)
    assert "_Broken.create_index_from_backup sends its own request" in violation


def test_an_exemption_is_stale_once_its_own_class_is_fixed() -> None:
    exempt = {
        "_Fixed.create_index_from_backup": "a reason",
        "_Broken.create_index_from_backup": "a reason",
    }
    found = [
        finding for cls in (_Fixed, _Broken) for finding in findings(cls.create_index_from_backup)
    ]
    violations, (stale,) = without_listed(Path(__file__), exempt, found)
    assert violations == []
    assert "_Fixed.create_index_from_backup is exempt but no longer breaks the rule" in stale
