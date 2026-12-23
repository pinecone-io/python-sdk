"""On a new resource, ``list()`` returns a paginator over every item.

The check reads the return annotation of ``list`` on every public resource class, sync,
async, gRPC and admin. Older resources that return something else are in ``EXEMPT``.
``list`` on an index client lists vector IDs. It is a vector method, not a resource's.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import FunctionType
from typing import Any, get_origin

import pytest

from pinecone import AsyncIndex, Index
from pinecone._internal.keyword_only import keyword_only_methods
from pinecone.grpc import GrpcIndex
from pinecone.models import pagination
from pinecone.models.pagination import AsyncPaginator, Paginator
from pinecone.models.pagination import Paginator as Pages
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import RULES, enforce, where
from tests.unit.architecture._subjects import client_classes, public_methods

RULE = RULES["10"]

INDEX_CLIENTS = (Index, AsyncIndex, GrpcIndex)

_ONE_PAGE = "returns one page, and callers read its pagination token"
_ALL_ITEMS = "returns a list object that holds every item, and callers index it"
_PAGES = "iterates over pages, and callers read each page's own fields"
EXEMPT = {
    "ApiKeys": _ALL_ITEMS,
    "BackupSchedules": _ONE_PAGE,
    "Backups": _ONE_PAGE,
    "Collections": _ALL_ITEMS,
    "ModelResource": _ALL_ITEMS,
    "NamespaceAliases": _PAGES,
    "Namespaces": _PAGES,
    "Organizations": _ALL_ITEMS,
    "Projects": _ALL_ITEMS,
    "RestoreJobs": _ONE_PAGE,
}
"""Resource classes by name, without the ``Async`` or ``Grpc`` prefix."""


def _is_async(cls: type) -> bool:
    return cls.__name__.startswith("Async")


def resource_name(cls: type) -> str:
    return cls.__name__.removeprefix("Async").removeprefix("Grpc")


def _resolved(node: ast.expr, names: dict[str, Any]) -> Any:
    """What a plain or dotted name refers to in the module, or ``None``."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        return getattr(_resolved(node.value, names), node.attr, None)
    return None


def _is_items_of(paginator: type, annotation: str, names: dict[str, Any]) -> bool:
    """Whether *annotation* is *paginator* with an item type, under any name.

    A name the module imports only for type checking can't be resolved, so it is
    compared as text.
    """
    try:
        parsed = ast.parse(annotation, mode="eval").body
    except SyntaxError:
        return False
    if not isinstance(parsed, ast.Subscript):
        return get_origin(_resolved(parsed, names)) is paginator
    named = _resolved(parsed.value, names)
    if named is None:
        return ast.unparse(parsed.value).rpartition(".")[2] == paginator.__name__
    return named is paginator


def list_problem(cls: type, function: FunctionType) -> str | None:
    """Why ``list`` on *cls* does not hand back a paginator of the matching kind."""
    paginator = AsyncPaginator if _is_async(cls) else Paginator
    returned = str(function.__annotations__.get("return", "nothing it declares"))
    if not _is_items_of(paginator, returned, inspect.unwrap(function).__globals__):
        return f"returns {returned}, not {paginator.__name__}[Item]"
    if inspect.iscoroutinefunction(function):
        return "is a coroutine, so a caller has to await it before the loop"
    return None


def findings(classes: Iterable[type]) -> Iterator[tuple[str, str]]:
    """``(resource name, message)`` for each class whose ``list`` breaks the rule."""
    for cls in classes:
        function = public_methods(cls).get("list")
        problem = list_problem(cls, function) if function is not None else None
        if function is not None and problem is not None:
            yield resource_name(cls), f"{where(function)}  {cls.__name__}.list {problem}"


def resource_classes() -> list[type]:
    return [cls for cls in client_classes() if cls not in INDEX_CLIENTS]


def test_list_on_a_resource_returns_a_paginator() -> None:
    remaining, stale = without_listed(Path(__file__), EXEMPT, findings(resource_classes()))
    enforce(
        RULE,
        remaining,
        change="return Paginator[Item] or AsyncPaginator[Item] from list(), and give the "
        "method that returns one page a name of its own, the way Assistants.list and "
        "Assistants.list_page do in pinecone/client/assistants.py",
        exemption=f"add the resource and a reason to EXEMPT in {Path(__file__).name}",
        stale=stale,
    )


def test_the_check_reads_the_resources_of_every_client() -> None:
    listed = {cls.__name__ for cls in resource_classes() if "list" in public_methods(cls)}
    assert {"Assistants", "AsyncAssistants", "GrpcNamespaces", "Users"} <= listed
    assert {resource_name(cls) for cls in resource_classes()} >= set(EXEMPT)


class ThingList: ...


Things = Paginator[str]
Names = list[str]


class OnePage:
    def list(self) -> ThingList:
        raise NotImplementedError


class PlainList:
    def list(self) -> list[str]:
        raise NotImplementedError


class IteratesPages:
    def list(self) -> Iterator[ThingList]:
        raise NotImplementedError


class PaginatorOrList:
    def list(self) -> Paginator[str] | list[str]:
        raise NotImplementedError


class AliasOfAList:
    def list(self) -> Names:
        raise NotImplementedError


class Undeclared:
    def list(self):
        raise NotImplementedError


class NoItemType:
    def list(self) -> Paginator:  # type: ignore[type-arg]
        raise NotImplementedError


class AsyncOnePage:
    async def list(self) -> ThingList:
        raise NotImplementedError


class AsyncWithSyncPaginator:
    def list(self) -> Paginator[str]:
        raise NotImplementedError


class AsyncCoroutine:
    async def list(self) -> AsyncPaginator[str]:
        raise NotImplementedError


@keyword_only_methods
class AsyncKeywordOnlyCoroutine:
    async def list(self, *, limit: int) -> AsyncPaginator[str]:
        raise NotImplementedError


class Inherits(OnePage): ...


@pytest.mark.parametrize(
    ("cls", "problem"),
    [
        (OnePage, "returns ThingList, not Paginator[Item]"),
        (PlainList, "returns list[str], not Paginator[Item]"),
        (IteratesPages, "returns Iterator[ThingList], not Paginator[Item]"),
        (PaginatorOrList, "returns Paginator[str] | list[str], not Paginator[Item]"),
        (AliasOfAList, "returns Names, not Paginator[Item]"),
        (Undeclared, "returns nothing it declares, not Paginator[Item]"),
        (NoItemType, "returns Paginator, not Paginator[Item]"),
        (AsyncOnePage, "returns ThingList, not AsyncPaginator[Item]"),
        (AsyncWithSyncPaginator, "returns Paginator[str], not AsyncPaginator[Item]"),
        (AsyncCoroutine, "is a coroutine"),
        (AsyncKeywordOnlyCoroutine, "is a coroutine"),
        (Inherits, "returns ThingList, not Paginator[Item]"),
    ],
)
def test_check_catches_each_other_return_type(cls: type, problem: str) -> None:
    [(name, message)] = findings([cls])
    assert name == resource_name(cls)
    assert message.startswith("tests/unit/architecture/test_paginated_list.py:")
    assert f"{cls.__name__}.list {problem}" in message


class Paginated:
    def list(self) -> Paginator[str]:
        raise NotImplementedError


class PaginatedThroughAModule:
    def list(self) -> pagination.Paginator[str]:
        raise NotImplementedError


class PaginatedUnderAnotherName:
    def list(self) -> Pages[str]:
        raise NotImplementedError


class PaginatedThroughAnAlias:
    def list(self) -> Things:
        raise NotImplementedError


@keyword_only_methods
class KeywordOnlyThroughAnAlias:
    def list(self, *, limit: int) -> Things:
        raise NotImplementedError


@keyword_only_methods
class KeywordOnlyUnderAnotherName:
    def list(self, *, limit: int) -> Pages[str]:
        raise NotImplementedError


class AsyncPaginated:
    def list(self) -> AsyncPaginator[str]:
        raise NotImplementedError


class WithoutList:
    def describe(self) -> ThingList:
        raise NotImplementedError


@pytest.mark.parametrize(
    "cls",
    [
        Paginated,
        PaginatedThroughAModule,
        PaginatedUnderAnotherName,
        PaginatedThroughAnAlias,
        KeywordOnlyThroughAnAlias,
        KeywordOnlyUnderAnotherName,
        AsyncPaginated,
        WithoutList,
    ],
)
def test_check_accepts_a_paginator_and_a_resource_without_list(cls: Any) -> None:
    assert list(findings([cls])) == []


def test_check_accepts_a_paginator_imported_only_for_type_checking() -> None:
    assert _is_items_of(Paginator, "Paginator[str]", {})
    assert _is_items_of(Paginator, "pagination.Paginator[str]", {})
    assert not _is_items_of(Paginator, "ThingList[str]", {})


def test_an_exemption_that_no_longer_applies_is_reported(tmp_path: Path) -> None:
    table = tmp_path / "table.py"
    table.write_text('EXEMPT = {\n    "Paginated": "one page",\n}\n', encoding="utf-8")
    remaining, stale = without_listed(table, {"Paginated": "one page"}, findings([Paginated]))
    assert remaining == []
    assert len(stale) == 1
    assert "no longer breaks the rule" in stale[0]
