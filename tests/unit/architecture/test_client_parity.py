"""The sync, async and gRPC clients offer the same methods.

Classes are paired without a list. Every class in ``pinecone/client/<module>.py`` pairs
with ``Async<Name>`` in the async module of the same name, and every ``Grpc<Name>``
resource pairs with ``<Name>``. The clients themselves are paired by hand. A class with no
twin fails, so a new resource cannot ship on one client only.

For each pair the public members and ``__repr__`` must match, and so must each parameter's name, kind,
default and type, and the return type. The order of keyword-only parameters does not
matter. ``Async`` and ``Grpc`` prefixes in a type are ignored, so ``AsyncPaginator[T]``
matches ``Paginator[T]``.

``Admin`` has no async client, so its resources have no twins to compare.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import pytest

import pinecone.async_client
import pinecone.client
import pinecone.grpc
from pinecone import AsyncIndex, AsyncPinecone, Index, Pinecone
from pinecone.grpc import GrpcIndex
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import RULES, enforce, where

RULE = RULES["3"]

CLIENT_PAIRS: tuple[tuple[type, type], ...] = (
    (Pinecone, AsyncPinecone),
    (Index, AsyncIndex),
    (Index, GrpcIndex),
)

_FUTURE = "returns a future, which only the gRPC client offers"
_PROXY_MODULE = "both proxies are in this module, so neither has a twin module"
_LEGACY = "the 9.x spelling, kept for old callers of the sync client"
EXEMPT = {
    "AsyncPinecone.Index": _LEGACY,
    "AsyncPinecone.IndexAsyncio(return)": "returns AsyncIndex from both clients",
    "AsyncPinecone.index(grpc)": "gRPC has no async client",
    "AsyncPinecone.index(pool_threads)": _LEGACY,
    "AsyncPinecone.index(return)": "the sync method can return a GrpcIndex",
    "GrpcIndex.__repr__": "shows the host; the REST index clients keep Python's default",
    "GrpcIndex.documents": "document operations have no gRPC endpoint",
    "Index.delete_async": _FUTURE,
    "Index.fetch_async": _FUTURE,
    "Index.query_async": _FUTURE,
    "Index.query_namespaces_async": _FUTURE,
    "Index.update_async": _FUTURE,
    "Index.upsert_async": _FUTURE,
    "_AssistantNamespaceProxy": _PROXY_MODULE,
    "_AsyncAssistantNamespaceProxy": _PROXY_MODULE,
}

_PREFIX = re.compile(r"\b(_?)(?:Async|Grpc)(?=[A-Z])")


class Finding(NamedTuple):
    """One difference. *place* names what is missing or different, as EXEMPT spells it."""

    place: str
    text: str


def _modules(package: ModuleType) -> dict[str, ModuleType]:
    names = [info.name for info in pkgutil.iter_modules(package.__path__)]
    return {name: importlib.import_module(f"{package.__name__}.{name}") for name in names}


def _classes(module: ModuleType | None) -> dict[str, type]:
    if module is None:
        return {}
    return {
        name: member
        for name, member in vars(module).items()
        if inspect.isclass(member) and member.__module__ == module.__name__
    }


def _twin_name(name: str) -> str:
    bare = name.lstrip("_")
    return f"{name[: len(name) - len(bare)]}Async{bare}"


def pair_modules(
    sync: dict[str, ModuleType], asynchronous: dict[str, ModuleType]
) -> tuple[list[tuple[type, type]], list[Finding]]:
    """The class pairs in two packages, and the classes that have no twin."""
    pairs: list[tuple[type, type]] = []
    alone: list[Finding] = []
    paired_by_hand = {cls for pair in CLIENT_PAIRS for cls in pair}
    for name in sorted({*sync, *asynchronous}):
        sync_classes = _classes(sync.get(name))
        async_classes = _classes(asynchronous.get(name))
        for class_name, cls in sync_classes.items():
            twin = async_classes.pop(_twin_name(class_name), None)
            if twin is None:
                text = f"{where(cls)}  {class_name} has no {_twin_name(class_name)}"
                alone.append(Finding(class_name, text))
            else:
                pairs.append((cls, twin))
        alone += [
            Finding(class_name, f"{where(cls)}  {class_name} has no sync class")
            for class_name, cls in async_classes.items()
            if cls not in paired_by_hand
        ]
    return pairs, alone


def all_pairs() -> tuple[list[tuple[type, type]], list[Finding]]:
    sync = _modules(pinecone.client)
    pairs, alone = pair_modules(sync, _modules(pinecone.async_client))
    for module_name, module in _modules(pinecone.grpc).items():
        for name, cls in _classes(module).items():
            if name.startswith("Grpc") and not module_name.startswith("_"):
                twin = _classes(sync.get(module_name)).get(name.removeprefix("Grpc"))
                if twin is None:
                    alone.append(Finding(name, f"{where(cls)}  {name} has no sync class"))
                else:
                    pairs.append((twin, cls))
    return [*CLIENT_PAIRS, *pairs], alone


def _public(cls: type) -> dict[str, Any]:
    return {
        name: inspect.getattr_static(cls, name)
        for name in dir(cls)
        if not name.startswith("_") or name == "__repr__"
    }


def _function(member: Any) -> Any:
    """The function behind a property or method, or ``None`` for any other attribute."""
    func = member.fget if isinstance(member, property) else getattr(member, "__func__", member)
    return func if inspect.isfunction(func) else None


def _type_text(annotation: Any) -> str:
    text = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
    return _PREFIX.sub(r"\1", re.sub(r"['\"]|\bbuiltins\.", "", text))


def _positional(signature: inspect.Signature) -> list[str]:
    keyword_only = inspect.Parameter.KEYWORD_ONLY
    return [name for name, p in signature.parameters.items() if p.kind is not keyword_only]


def _same_default(a: Any, b: Any) -> bool:
    types = {type(a), type(b)}
    return bool(a == b) and (len(types) == 1 or types == {int, float})


def _signature_differences(left: Any, right: Any) -> Iterator[tuple[str, str]]:
    """``(part, problem)`` for each way the signature of *right* differs from *left*'s."""
    ours, theirs = inspect.signature(left), inspect.signature(right)
    for name in {**ours.parameters, **theirs.parameters}:
        a, b = ours.parameters.get(name), theirs.parameters.get(name)
        if a is None or b is None:
            yield name, f"only one of them takes {name}="
        elif a.kind is not b.kind:
            yield (
                name,
                f"{name} is {a.kind.description} in one and {b.kind.description} in the other",
            )
        elif not _same_default(a.default, b.default):
            yield name, f"{name} defaults to {a.default!r} in one and {b.default!r} in the other"
        elif _type_text(a.annotation) != _type_text(b.annotation):
            yield name, f"{name} is {a.annotation} in one and {b.annotation} in the other"
    if set(_positional(ours)) == set(_positional(theirs)) and _positional(ours) != _positional(
        theirs
    ):
        yield "order", "the positional parameters are in a different order"
    if _type_text(ours.return_annotation) != _type_text(theirs.return_annotation):
        yield "return", f"returns {ours.return_annotation} and {theirs.return_annotation}"


def _is_awaited(func: Any) -> bool:
    func = inspect.unwrap(func)
    return inspect.iscoroutinefunction(func) or inspect.isasyncgenfunction(func)


def compare(left: type, right: type) -> Iterator[Finding]:
    """Every public difference between two paired classes."""
    ours, theirs = _public(left), _public(right)
    for name in sorted({*ours, *theirs}):
        if name not in ours or name not in theirs:
            has, lacks = (left, right) if name in ours else (right, left)
            func = _function({**theirs, **ours}[name])
            place = f"{lacks.__name__}.{name}"
            text = f"{where(func or has)}  {has.__name__}.{name} has no {place}"
            yield Finding(place, text)
            continue
        a, b = _function(ours[name]), _function(theirs[name])
        place = f"{right.__name__}.{name}"
        both = f"{left.__name__}.{name} and {place}"
        if type(ours[name]) is not type(theirs[name]) or (a is None) is not (b is None):
            yield Finding(place, f"{where(b or right)}  {both} are different kinds of member")
        elif a is not None:
            for part, problem in _signature_differences(a, b):
                yield Finding(f"{place}({part})", f"{where(b)}  {both}: {problem}")
            if _is_awaited(a):
                yield Finding(place, f"{where(a)}  {left.__name__}.{name} is a coroutine")
            if "Async" not in right.__name__:
                if _is_awaited(b):
                    yield Finding(place, f"{where(b)}  {place} is a coroutine")
                continue
            returns = str(inspect.signature(b).return_annotation)
            if (
                isinstance(theirs[name], property)
                or name == "__repr__"
                or _is_awaited(b)
                or returns.startswith("Async")
            ):
                continue
            yield Finding(place, f"{where(b)}  {place} blocks, because it is not a coroutine")


def test_every_client_offers_the_same_methods() -> None:
    pairs, alone = all_pairs()
    found = [*alone, *(finding for pair in pairs for finding in compare(*pair))]
    violations, stale = without_listed(Path(__file__), EXEMPT, found)
    enforce(
        RULE,
        violations,
        exemption="add the place and a reason to EXEMPT in this file",
        stale=stale,
    )


def test_the_walk_finds_every_pair() -> None:
    pairs, _ = all_pairs()
    names = {(left.__name__, right.__name__) for left, right in pairs}
    assert ("Documents", "AsyncDocuments") in names
    assert ("Namespaces", "GrpcNamespaces") in names
    assert len(pairs) >= 17
    assert sum(len(_public(left).keys() & _public(right)) for left, right in pairs) >= 190


class _Things:
    def same(self, *, a: int, b: float = 1) -> Iterator[int]:
        raise NotImplementedError

    def sync_only(self) -> None: ...

    def renamed(self, *, a: int) -> None: ...

    def kind(self, *, a: int) -> None: ...

    def default(self, *, a: str | None = None) -> None: ...

    def default_type(self, *, a: object = False) -> None: ...

    def annotation(self, *, a: int) -> None: ...

    def returned(self) -> int:
        raise NotImplementedError

    def order(self, a: int, b: int) -> None: ...

    def blocks(self) -> None: ...

    def member(self) -> None: ...

    def __repr__(self) -> str:
        raise NotImplementedError


class _AsyncThings:
    async def same(self, *, b: float = 1.0, a: int) -> AsyncIterator[int]:
        raise NotImplementedError

    async def async_only(self) -> None: ...

    async def renamed(self, *, b: int) -> None: ...

    async def kind(self, a: int) -> None: ...

    async def default(self, *, a: str | None = "") -> None: ...

    async def default_type(self, *, a: object = 0) -> None: ...

    async def annotation(self, *, a: str) -> None: ...

    async def returned(self) -> str:
        raise NotImplementedError

    async def order(self, b: int, a: int) -> None: ...

    def blocks(self) -> None: ...

    @property
    def member(self) -> None: ...


class _GrpcThings(_Things):
    async def blocks(self) -> None: ...

    def default_type(self, *, a: object = 0) -> None: ...


def test_check_flags_each_kind_of_difference() -> None:
    assert sorted(finding.place for finding in compare(_Things, _AsyncThings)) == [
        "_AsyncThings.__repr__",
        "_AsyncThings.annotation(a)",
        "_AsyncThings.blocks",
        "_AsyncThings.default(a)",
        "_AsyncThings.default_type(a)",
        "_AsyncThings.kind(a)",
        "_AsyncThings.member",
        "_AsyncThings.order(order)",
        "_AsyncThings.renamed(a)",
        "_AsyncThings.renamed(b)",
        "_AsyncThings.returned(return)",
        "_AsyncThings.sync_only",
        "_Things.async_only",
    ]


def test_check_flags_differences_on_a_grpc_class() -> None:
    assert [finding.place for finding in compare(_Things, _GrpcThings)] == [
        "_GrpcThings.blocks",
        "_GrpcThings.default_type(a)",
    ]


@pytest.mark.parametrize(("sync", "place"), [(True, "Gadgets"), (False, "AsyncGadgets")])
def test_check_flags_a_resource_with_no_twin(sync: bool, place: str) -> None:
    module = ModuleType("gadgets")
    module.__dict__[place] = type(place, (_Things,), {"__module__": "gadgets"})
    packages: tuple[dict[str, ModuleType], dict[str, ModuleType]] = ({}, {})
    packages[0 if sync else 1]["gadgets"] = module
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(f"{__name__}.where", lambda obj: obj.__name__)
        pairs, alone = pair_modules(*packages)
    assert pairs == []
    assert [finding.place for finding in alone] == [place]
