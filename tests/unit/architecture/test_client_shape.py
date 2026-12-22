"""Operations live on resource objects, and a client only hands those objects out.

The method allowlists stop a new flat method on the Pinecone and index clients. This
check closes the ways around them, on those clients and on ``Admin``:

* A public property must import a resource class inside its getter, build it, and keep
  it on ``self._<name>``. A property that returns a function is a flat method in disguise.
* A public method must not send its own request, unless it is a vector or lifecycle
  method. Private methods it calls count as part of it.
* ``Admin`` has no public method but ``close``.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pinecone import Admin, AsyncIndex, AsyncPinecone, Index, Pinecone
from pinecone.grpc import GrpcIndex, PineconeGRPC
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import RULES, enforce, where

RULE = RULES["1"]

CLASSES = (Pinecone, AsyncPinecone, PineconeGRPC, Index, AsyncIndex, GrpcIndex, Admin)

RESOURCE_PACKAGES = (
    "pinecone.client",
    "pinecone.async_client",
    "pinecone.admin",
    "pinecone.grpc",
)
TRANSPORTS = frozenset({"_http", "_channel"})
PLAIN_VALUES = frozenset({"config", "host"})
LIFECYCLE_METHODS = frozenset({"close"})
VECTOR_METHODS = frozenset(
    {
        "delete",
        "describe_index_stats",
        "fetch",
        "fetch_by_metadata",
        "list",
        "list_paginated",
        "query",
        "query_namespaces",
        "search",
        "search_records",
        "update",
        "upsert",
        "upsert_from_dataframe",
        "upsert_records",
    }
)

_ASSISTANT = "an alias that wraps pc.assistants in a new proxy on each access"
_RESTORE = "restore from a backup, not yet on a resource"
_IMPORT = "bulk import, not yet on a resource"
EXEMPT = {
    "Pinecone.assistant": _ASSISTANT,
    "Pinecone.create_index_from_backup": _RESTORE,
    "AsyncPinecone.assistant": _ASSISTANT,
    "AsyncPinecone.create_index_from_backup": _RESTORE,
    "PineconeGRPC.assistant": _ASSISTANT,
    "PineconeGRPC.create_index_from_backup": _RESTORE,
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


def _parse(func: Any) -> ast.AST:
    return ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(func))))


def _self_attribute(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.attr if node.value.id == "self" else None
    return None


def _resource_classes(getter: ast.AST) -> set[str]:
    """Local names the getter gives to classes it imports from a resource package."""
    return {
        alias.asname or alias.name
        for node in ast.walk(getter)
        if isinstance(node, ast.ImportFrom) and node.module is not None
        if node.module.startswith(RESOURCE_PACKAGES)
        for alias in node.names
        if inspect.isclass(getattr(importlib.import_module(node.module), alias.name))
    }


def _builds_once(getter: ast.AST, attribute: str) -> bool:
    """Whether each assignment to ``self.<attribute>`` sits under ``if self.<attribute> is None:``."""

    def assignments(tree: ast.AST) -> set[int]:
        return {
            id(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and attribute in map(_self_attribute, node.targets)
        }

    guarded: set[int] = set()
    for node in ast.walk(getter):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and _self_attribute(node.test.left) == attribute
            and isinstance(node.test.ops[0], ast.Is)
        ):
            guarded.update(*map(assignments, node.body))
    return assignments(getter) <= guarded


def property_problem(name: str, getter: Any) -> str | None:
    """Why the getter of property *name* does not hand out a lazy, cached resource."""
    tree = _parse(getter)
    built_from = {
        target.attr: node.value.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        for target in node.targets
        if _self_attribute(target) is not None and isinstance(target, ast.Attribute)
    }
    if not _resource_classes(tree):
        return "imports no resource class inside its getter"
    if built_from.get(f"_{name}") not in _resource_classes(tree):
        return f"does not build that class and keep it on self._{name}"
    if not _builds_once(tree, f"_{name}"):
        return f"builds a new resource even if self._{name} already holds one"
    returned = [node.value for node in ast.walk(tree) if isinstance(node, ast.Return)]
    if any(value is None or _self_attribute(value) != f"_{name}" for value in returned):
        return f"returns something other than self._{name}"
    return None


def sends_requests(cls: type, name: str) -> bool:
    """Whether method *name* touches a transport, itself or through a private method."""
    seen: set[str] = set()
    pending = [name]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        used = set(map(_self_attribute, ast.walk(_parse(getattr(cls, current)))))
        if used & TRANSPORTS:
            return True
        pending += [
            attr
            for attr in used
            if attr is not None
            and attr.startswith("_")
            and inspect.isfunction(inspect.getattr_static(cls, attr, None))
        ]
    return False


def findings(cls: type) -> Iterator[tuple[str, str]]:
    """``(Class.member, path:line  problem)`` for each public member that breaks the rule."""
    for name in dir(cls):
        if name.startswith("_"):
            continue
        member = inspect.getattr_static(cls, name)
        label = f"{cls.__name__}.{name}"
        if isinstance(member, property):
            problem = None if name in PLAIN_VALUES else property_problem(name, member.fget)
            if problem is not None:
                yield label, f"{where(member)}  the property {label} {problem}"
        elif not isinstance(member, (staticmethod, classmethod)) and not inspect.isfunction(member):
            yield label, f"{where(cls)}  {label} is neither a method nor a property"
        elif name in LIFECYCLE_METHODS:
            continue
        elif issubclass(cls, Admin):
            yield label, f"{where(getattr(cls, name))}  {label} is a flat method on Admin"
        elif name not in VECTOR_METHODS and sends_requests(cls, name):
            yield label, f"{where(getattr(cls, name))}  {label} sends its own request"


def test_clients_only_hand_out_resources() -> None:
    found = [finding for cls in CLASSES for finding in findings(cls)]
    violations, stale = without_listed(Path(__file__), EXEMPT, found)
    enforce(
        RULE,
        dict.fromkeys(violations),
        change="move the operation to a resource class and expose it through a lazy, cached "
        "property, the way pc.backups.create() works",
        exemption="add `Class.name` and a reason to EXEMPT in this file",
        stale=stale,
    )


def test_the_scan_reaches_every_client() -> None:
    names = {cls: [n for n in dir(cls) if not n.startswith("_")] for cls in CLASSES}
    assert all(len(found) >= 8 for found in names.values()), names


def _helper() -> None:
    """Stands in for a function a property could return."""


class _BadPinecone:
    _http: Any = None
    _channel: Any = None
    _cached_but_returns_a_method: Any = None

    @property
    def returns_a_function(self) -> Any:
        return _helper

    @property
    def not_cached(self) -> Any:
        from pinecone.client.backups import Backups

        return Backups(http=self._http)

    @property
    def rebuilt_each_time(self) -> Any:
        from pinecone.client.backups import Backups

        self._rebuilt_each_time = Backups(http=self._http)
        return self._rebuilt_each_time

    @property
    def cached_but_returns_a_method(self) -> Any:
        from pinecone.client.backups import Backups

        if self._cached_but_returns_a_method is None:
            self._cached_but_returns_a_method = Backups(http=self._http)
        return self._cached_but_returns_a_method.create

    @property
    def builds_no_class(self) -> Any:
        from pinecone.client.backups import Backups  # noqa: F401

        self._builds_no_class = _helper()  # type: ignore[func-returns-value]
        return self._builds_no_class

    def sends(self) -> Any:
        return self._http.post("/things")

    def sends_over_grpc(self) -> Any:
        return self._channel.things()

    def sends_through_a_helper(self) -> Any:
        return self._send()

    def _send(self) -> Any:
        http = self._http
        return http.post("/things")

    descriptor = object()


class _GoodPinecone:
    _http: Any = None
    _backups: Any = None

    @property
    def backups(self) -> Any:
        if self._backups is None:
            from pinecone.client.backups import Backups as _Backups

            self._backups = _Backups(http=self._http)
        return self._backups

    def create_backup(self) -> Any:
        return self.backups.create(index_name="movies")


class _BadAdmin(Admin):
    def create_project(self) -> Any:
        return self.projects.create(name="movies")


@pytest.mark.parametrize(
    ("name", "problem"),
    [
        ("returns_a_function", "imports no resource class inside its getter"),
        ("not_cached", "does not build that class and keep it on self._not_cached"),
        ("rebuilt_each_time", "builds a new resource even if self._rebuilt_each_time"),
        ("cached_but_returns_a_method", "returns something other than self._cached_but"),
        ("builds_no_class", "does not build that class and keep it on self._builds_no_class"),
        ("sends", "sends its own request"),
        ("sends_over_grpc", "sends its own request"),
        ("sends_through_a_helper", "sends its own request"),
        ("descriptor", "is neither a method nor a property"),
    ],
)
def test_check_flags_each_way_around_a_resource(name: str, problem: str) -> None:
    assert problem in dict(findings(_BadPinecone))[f"_BadPinecone.{name}"]


def test_check_flags_a_flat_method_on_admin() -> None:
    assert [name for name, _ in findings(_BadAdmin)] == ["_BadAdmin.create_project"]


def test_check_accepts_a_lazy_resource_and_a_method_that_forwards_to_it() -> None:
    assert list(findings(_GoodPinecone)) == []


def test_an_exemption_covers_only_the_class_it_names() -> None:
    borrowed = type(
        "Index", (), {"create_index_from_backup": _BadPinecone.__dict__["returns_a_function"]}
    )
    (violation,), _ = without_listed(Path(__file__), EXEMPT, findings(borrowed))
    assert "the property Index.create_index_from_backup imports no resource class" in violation


def test_an_exemption_is_stale_once_its_own_class_is_fixed() -> None:
    fixed = type("Fixed", (), {"start": _GoodPinecone.create_backup})
    broken = type("Broken", (), {"start": _BadPinecone.sends})
    exempt = {"Fixed.start": "a reason", "Broken.start": "a reason"}
    found = [finding for cls in (fixed, broken) for finding in findings(cls)]
    violations, (stale,) = without_listed(Path(__file__), exempt, found)
    assert violations == []
    assert "Fixed.start is exempt but no longer breaks the rule" in stale
