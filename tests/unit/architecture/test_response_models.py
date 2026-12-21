"""Every response is a keyword-only struct with ``to_dict()`` and open values.

The check starts from the return annotation of each public method on every client and
resource, so a new response model needs no entry here. It reads the names out of the
annotation, because many are imported only for type checking. A name must be a plain
container, a client or resource, or an SDK type with ``to_dict()``. ``Any`` and ``dict``
fail, since they hide the type.

Every struct in the package is also keyword-only, so a field can be added anywhere, and no
struct decoded from a response has a field that holds only a ``Literal`` or an ``Enum``.
"""

from __future__ import annotations

import ast
import builtins
import enum
import inspect
from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from pathlib import Path
from types import FunctionType
from typing import Any, Literal, get_args, get_origin

import msgspec
import pytest

from pinecone.models._mixin import StructDictMixin
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce, where
from tests.unit.architecture._subjects import (
    classes_defined_in,
    client_classes,
    family_name,
    package_modules,
    public_methods,
)

RULE = RULES["12"]

CONTAINERS = frozenset({"AsyncIterator", "Iterator", "None", "bool", "list"})

_PAGES = "hands out response objects one page or item at a time"
_STREAM = "hands out response chunks as they arrive"
EXEMPT = {
    "Paginator": _PAGES,
    "AsyncPaginator": _PAGES,
    "PineconeFuture": "resolves to a response object",
    "ChatStream": _STREAM,
    "AsyncChatStream": _STREAM,
    "ChatCompletionStream": _STREAM,
    "AsyncChatCompletionStream": _STREAM,
    "Pinecone.IndexAsyncio": "a 9.x method that returns a client, not a response",
}

_VECTOR = "callers build it by position, as Vector('id', [0.1])"
POSITIONAL_STRUCTS = {
    "Vector": _VECTOR,
    "SparseValues": "callers build it by position, as SparseValues([1], [0.5])",
}


def _names_in(annotation: object) -> Iterator[str]:
    """Each type name in a return annotation, which is a string in every SDK module."""
    if annotation is inspect.Signature.empty:
        return
    tree = ast.parse(str(annotation), mode="eval")
    modules = {node.value for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            yield node.attr
        elif isinstance(node, ast.Name) and node not in modules:
            yield node.id
        elif isinstance(node, ast.Constant) and node.value is None:
            yield "None"


def return_problems(
    function: FunctionType, owner: str, sdk_types: dict[str, type], clients: set[str]
) -> Iterator[tuple[str, str]]:
    """The key an exemption would use, and what is wrong, for each name *function* returns."""
    at = f"{where(function)}  {owner}.{function.__name__} returns"
    for name in _names_in(inspect.signature(function).return_annotation):
        sdk_type = sdk_types.get(name)
        if name in CONTAINERS or name in clients:
            continue
        if sdk_type is None:
            yield family_name(function), f"{at} {name}, which hides the type of the response"
        elif not callable(getattr(sdk_type, "to_dict", None)):
            yield name, f"{at} {name}, which has no to_dict()"


def _sdk_types() -> dict[str, type]:
    return {cls.__name__: cls for cls in classes_defined_in(package_modules())}


def _structs(sdk_types: Iterable[type]) -> list[type[msgspec.Struct]]:
    return [cls for cls in sdk_types if issubclass(cls, msgspec.Struct)]


def positional_structs(structs: Iterable[type[msgspec.Struct]]) -> Iterator[tuple[str, str]]:
    for cls in structs:
        parameters = inspect.signature(cls).parameters.values()
        positional = [p.name for p in parameters if p.kind is not p.KEYWORD_ONLY]
        if positional:
            text = f"{where(cls)}  {cls.__name__} takes {', '.join(positional)} by position"
            yield cls.__name__, text


def _closed_types_in(annotation: Any) -> Iterator[str]:
    """Each ``Literal`` and ``Enum`` in *annotation*, unless it is joined with ``str``."""
    if get_origin(annotation) is Literal:
        yield str(annotation).replace("typing.", "")
    elif isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        yield annotation.__name__
    elif str not in get_args(annotation):
        for argument in get_args(annotation):
            yield from _closed_types_in(argument)


def _is_request(cls: type[msgspec.Struct]) -> bool:
    return (
        cls.__name__.endswith(("Request", "Input")) or cls.__struct_config__.forbid_unknown_fields
    )


def closed_fields(structs: Iterable[type[msgspec.Struct]]) -> Iterator[str]:
    for cls in structs:
        for field in [] if _is_request(cls) else msgspec.structs.fields(cls):
            for closed in _closed_types_in(field.type):
                yield f"{where(cls)}  {cls.__name__}.{field.name} accepts only {closed}"


def _table(name: str) -> str:
    return f"{Path(__file__).relative_to(REPO_ROOT).as_posix()} {name}"


def test_every_method_returns_a_type_with_to_dict() -> None:
    sdk_types, classes = _sdk_types(), client_classes()
    clients = {cls.__name__ for cls in classes if not issubclass(cls, Future)}
    problems = [
        problem
        for cls in classes
        if cls.__name__ in clients
        for function in public_methods(cls).values()
        for problem in return_problems(function, cls.__name__, sdk_types, clients)
    ]
    violations, stale = without_listed(_table("EXEMPT"), EXEMPT, problems)
    enforce(
        RULE,
        dict.fromkeys(violations),
        change="add StructDictMixin to the response class, as ContextOptions in "
        "pinecone/models/assistant/options.py does, and name that class as the return type",
        exemption="add the type or the method and a reason to EXEMPT in this file",
        stale=stale,
    )


def test_every_struct_is_keyword_only() -> None:
    structs = _structs(classes_defined_in(package_modules()))
    assert len(structs) > 190
    violations, stale = without_listed(
        _table("POSITIONAL_STRUCTS"), POSITIONAL_STRUCTS, positional_structs(structs)
    )
    enforce(
        RULE,
        violations,
        change="set kw_only=True on the struct, the way BackupModel does",
        exemption="add the struct and a reason to POSITIONAL_STRUCTS in this file",
        stale=stale,
    )


def test_no_response_field_accepts_only_known_values() -> None:
    enforce(
        RULES["6"],
        closed_fields(_structs(classes_defined_in(package_modules()))),
        change="type the field as str and name the known values in the docstring, the way "
        "BackupModel.status does",
    )


class _Bare(msgspec.Struct, kw_only=True):
    count: int = 0


class _Color(enum.Enum):
    RED = "red"


class _Complete(StructDictMixin, msgspec.Struct, kw_only=True):
    count: int = 0


class _Positional(msgspec.Struct):
    count: int = 0


class _Closed(msgspec.Struct, kw_only=True):
    status: Literal["Ready"] | None = None
    colors: list[_Color] = []
    name: str = ""


class _Things:
    def bare(self) -> _Bare | None: ...

    def paged(self) -> list[_Bare]: ...  # type: ignore[empty-body]

    def hidden(self) -> Any: ...

    def mapping(self) -> dict[str, int]: ...  # type: ignore[empty-body]

    def fine(self) -> builtins.list[_Complete]: ...  # type: ignore[empty-body]


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("bare", ["_Bare, which has no to_dict()"]),
        ("paged", ["_Bare, which has no to_dict()"]),
        ("hidden", ["Any, which hides the type of the response"]),
        ("fine", []),
    ],
)
def test_check_flags_each_kind_of_return(method: str, expected: list[str]) -> None:
    sdk_types: dict[str, type] = {"_Bare": _Bare, "_Complete": _Complete}
    problems = return_problems(vars(_Things)[method], "_Things", sdk_types, set())
    assert [text.partition(" returns ")[2] for _, text in problems] == expected


def test_check_flags_a_plain_mapping() -> None:
    problems = dict(return_problems(vars(_Things)["mapping"], "_Things", {}, set()))
    assert "_Things.mapping" in problems


def test_check_flags_a_struct_that_takes_positional_fields() -> None:
    assert [name for name, _ in positional_structs([_Positional, _Bare])] == ["_Positional"]


def test_check_flags_a_literal_and_an_enum() -> None:
    assert [text.split("  ")[1] for text in closed_fields([_Closed])] == [
        "_Closed.status accepts only Literal['Ready']",
        "_Closed.colors accepts only _Color",
    ]
