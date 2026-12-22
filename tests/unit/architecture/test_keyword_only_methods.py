"""Public methods take keyword arguments, and say so when they are given positional ones.

A method may take one leading identifier by position, such as ``name`` or ``id``. Any more
and its parameters can no longer be reordered without breaking callers. Every client and
resource class carries ``@keyword_only_methods`` itself, even when its parent does or it has
nothing to guard yet. A method that takes none, inherited or not, must be guarded by the
decorator, so misuse names the parameters to use instead of raising Python's "takes 1
positional argument but 3 were given". A ``Future`` is what a call returns, so it is left out.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from pathlib import Path
from types import FunctionType
from typing import Any

import pytest

from pinecone import AsyncPinecone, Pinecone, PineconeValueError
from pinecone._internal import keyword_only
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import RULES, enforce, where
from tests.unit.architecture._subjects import client_classes, family_name, public_methods

RULE = RULES["8"]

_INFERENCE = "released with these parameters positional"
_DATAFRAME = "takes the 9.x order: the frame, namespace, batch size, progress, timeout"
_LEGACY = "a 9.x method, kept with its positional order for old callers"
EXEMPT = {
    "Inference.embed": _INFERENCE,
    "Inference.rerank": _INFERENCE,
    "Index.upsert_from_dataframe": _DATAFRAME,
    "Pinecone.Index": _LEGACY,
    "PineconeGRPC.Index": _LEGACY,
    "Pinecone.configure_index": _LEGACY,
    "Pinecone.create_collection": _LEGACY,
    "Pinecone.create_index": _LEGACY,
    "Pinecone.create_index_for_model": _LEGACY,
    "Pinecone.delete_index": _LEGACY,
    "AssistantsLegacyNamespaceMixin.create_assistant": _LEGACY,
    "AssistantsLegacyNamespaceMixin.delete_assistant": _LEGACY,
    "AssistantsLegacyNamespaceMixin.list_assistants_paginated": _LEGACY,
    "AssistantsLegacyNamespaceMixin.update_assistant": _LEGACY,
}


def _positional(function: FunctionType) -> list[str]:
    parameters = list(inspect.signature(function).parameters.values())[1:]
    names = []
    for parameter in parameters:
        if parameter.kind is parameter.VAR_POSITIONAL:
            names += [f"*{parameter.name}", f"*{parameter.name}"]
        elif parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD):
            names.append(parameter.name)
    return names


def too_many_positional(classes: Iterable[type]) -> Iterator[tuple[str, str]]:
    for cls in classes:
        for name, function in public_methods(cls).items():
            names = _positional(function)
            if len(names) > 1:
                listed = ", ".join(dict.fromkeys(names))
                text = f"{where(function)}  {cls.__name__}.{name} takes {listed} by position"
                yield family_name(function), text


def undecorated(classes: Iterable[type]) -> Iterator[str]:
    for cls in classes:
        if not issubclass(cls, Future) and keyword_only.DECORATED_MARK not in vars(cls):
            yield f"{where(cls)}  {cls.__name__} lacks @keyword_only_methods"


def _takes_only_keywords(function: FunctionType) -> bool:
    kinds = [p.kind for p in list(inspect.signature(function).parameters.values())[1:]]
    return inspect.Parameter.KEYWORD_ONLY in kinds and not _positional(function)


def unguarded(classes: Iterable[type]) -> Iterator[str]:
    for cls in classes:
        missing = [
            name
            for name, function in public_methods(cls).items()
            if _takes_only_keywords(function)
            and function.__code__.co_filename != keyword_only.__file__
        ]
        if missing:
            yield f"{where(cls)}  {cls.__name__} does not guard {', '.join(missing)}"


def test_methods_take_at_most_one_positional_argument() -> None:
    violations, stale = without_listed(
        Path(__file__),
        EXEMPT,
        too_many_positional(client_classes()),
    )
    enforce(
        RULE,
        dict.fromkeys(violations),
        change="put `*` after the leading identifier, the way Indexes.delete does",
        exemption="add the method and a reason to EXEMPT in this file",
        stale=stale,
    )


def test_every_class_has_the_decorator() -> None:
    enforce(
        RULE,
        undecorated(client_classes()),
        change="decorate the class with @keyword_only_methods from "
        "pinecone/_internal/keyword_only.py, the way Documents does",
    )


def test_every_class_guards_its_keyword_only_methods() -> None:
    enforce(
        RULE,
        unguarded(client_classes()),
        change="decorate the class with @keyword_only_methods from "
        "pinecone/_internal/keyword_only.py, the way Documents does",
    )


def test_the_walk_finds_the_clients_and_every_kind_of_resource() -> None:
    names = {cls.__name__ for cls in client_classes()}
    assert len(names) >= 20
    assert {
        "Pinecone",
        "AsyncIndex",
        "GrpcIndex",
        "PineconeGRPC",
        "Admin",
        "Backups",
        "AsyncBackups",
        "GrpcNamespaces",
        "ApiKeys",
    } <= names


class _Things:
    def fine(self, name: str, *, tags: dict[str, str] | None = None) -> None: ...

    def several(self, name: str, tags: dict[str, str]) -> None: ...

    def variadic(self, *ids: str) -> None: ...

    def keywords(self, *, name: str) -> None: ...


@keyword_only.keyword_only_methods
class _GuardedThings:
    def keywords(self, *, name: str) -> None: ...


class _OneIdentifier:
    def describe(self, name: str, *, timeout: float | None = None) -> None: ...

    def close(self) -> None: ...


class _InheritsTheDecorator(_GuardedThings): ...


class _Result(Future[None]): ...


def test_check_flags_a_method_with_several_positional_arguments() -> None:
    assert [name for name, _ in too_many_positional([_Things])] == [
        "_Things.several",
        "_Things.variadic",
    ]


def test_check_flags_a_class_with_an_unguarded_method() -> None:
    (problem,) = unguarded([_Things, _GuardedThings])
    assert problem.endswith("_Things does not guard keywords")


def test_check_flags_a_class_without_the_decorator_that_has_nothing_to_guard() -> None:
    assert not list(unguarded([_OneIdentifier]))
    (problem,) = undecorated([_OneIdentifier, _GuardedThings])
    assert problem.endswith("_OneIdentifier lacks @keyword_only_methods")


def test_check_flags_an_undecorated_subclass_of_a_decorated_class() -> None:
    (problem,) = undecorated([_InheritsTheDecorator, _GuardedThings])
    assert problem.endswith("_InheritsTheDecorator lacks @keyword_only_methods")


def test_check_leaves_out_what_a_call_returns() -> None:
    assert not list(undecorated([_Result]))


def test_misuse_names_the_parameters_to_use() -> None:
    pc: Any = Pinecone(api_key="test-key")
    with pytest.raises(PineconeValueError, match=r"create\(index_name=\.\.\."):
        pc.backups.create("movies", "nightly")


@pytest.mark.anyio
async def test_misuse_names_the_parameters_on_the_async_client() -> None:
    async with AsyncPinecone(api_key="test-key") as pc:
        backups: Any = pc.backups
        with pytest.raises(PineconeValueError, match=r"create\(index_name=\.\.\."):
            await backups.create("movies", "nightly")


def test_the_guard_keeps_the_real_signature() -> None:
    parameters = inspect.signature(Pinecone(api_key="test-key").backups.create).parameters
    assert next(iter(parameters)) == "index_name"
    assert all(p.kind is p.KEYWORD_ONLY for p in parameters.values())
