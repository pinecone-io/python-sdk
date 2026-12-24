"""Every response is a keyword-only struct with ``to_dict()`` and open values.

The check starts from the return annotation of each public method on every client and
resource, so a new response model needs no entry here. It looks up each name of the
annotation in the module that defines the method, because many are imported only for type
checking. A name must be a plain container, a client or resource, or an SDK type with
``to_dict()``. ``Any`` and ``dict`` fail, since they hide the type.

Every struct in the package, for a request or a response, is also keyword-only, so a field
can be added anywhere, and has no field that holds only a ``Literal`` or an ``Enum``.
"""

from __future__ import annotations

import ast
import builtins
import enum
import importlib
import inspect
import sys
from collections.abc import Collection, Iterable, Iterator
from concurrent.futures import Future
from pathlib import Path
from types import FunctionType, ModuleType, UnionType
from typing import Any, Literal, Union, get_args, get_origin

import msgspec
import pytest

from pinecone.models._mixin import StructDictMixin
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._import_scan import is_type_checking_guard, resolve_from
from tests.unit.architecture._rules import RULES, enforce, where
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


def _type_checking_import(module: ModuleType, name: str) -> object:
    """What *name* is bound to by an import under ``if TYPE_CHECKING:`` in *module*, or None."""
    for guard in ast.parse(inspect.getsource(module)).body:
        if not (isinstance(guard, ast.If) and is_type_checking_guard(guard.test)):
            continue
        for node in guard.body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for alias in node.names:
                if name != (alias.asname or alias.name):
                    continue
                if isinstance(node, ast.Import):
                    return importlib.import_module(alias.name)
                source = resolve_from(module.__name__, hasattr(module, "__path__"), node)
                return getattr(importlib.import_module(source), alias.name, None)
    return None


def _lookup(node: ast.expr, module: ModuleType) -> object:
    """The object that a name, or a dotted name, in an annotation in *module* refers to."""
    if isinstance(node, ast.Attribute):
        return getattr(_lookup(node.value, module), node.attr, None)
    if not isinstance(node, ast.Name):
        return None
    for namespace in (module, builtins):
        if hasattr(namespace, node.id):
            return getattr(namespace, node.id)
    return _type_checking_import(module, node.id)


def _types_in(annotation: object, module: ModuleType) -> Iterator[tuple[str, object]]:
    """Each type name in a return annotation, a string in every SDK module, and its type."""
    if annotation is inspect.Signature.empty:
        return
    tree = ast.parse(str(annotation), mode="eval")
    modules = {node.value for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            yield node.attr, _lookup(node, module)
        elif isinstance(node, ast.Name) and node not in modules:
            yield node.id, _lookup(node, module)
        elif isinstance(node, ast.Constant) and node.value is None:
            yield "None", None


def return_problems(
    function: FunctionType, owner: str, sdk_types: Collection[type], clients: Collection[type]
) -> Iterator[tuple[str, str]]:
    """The key an exemption would use, and what is wrong, for each name *function* returns."""
    at = f"{where(function)}  {owner}.{function.__name__} returns"
    annotation = inspect.signature(function).return_annotation
    for name, found in _types_in(annotation, sys.modules[function.__module__]):
        if found in clients:
            continue
        if found in sdk_types:
            if not callable(getattr(found, "to_dict", None)):
                yield name, f"{at} {name}, which has no to_dict()"
        elif name not in CONTAINERS:
            yield family_name(function), f"{at} {name}, which hides the type of the response"


def _structs(sdk_types: Iterable[type]) -> list[type[msgspec.Struct]]:
    return [cls for cls in sdk_types if issubclass(cls, msgspec.Struct)]


def positional_structs(structs: Iterable[type[msgspec.Struct]]) -> Iterator[tuple[str, str]]:
    for cls in structs:
        parameters = inspect.signature(cls).parameters.values()
        positional = [p.name for p in parameters if p.kind is not p.KEYWORD_ONLY]
        if positional:
            text = f"{where(cls)}  {cls.__name__} takes {', '.join(positional)} by position"
            yield cls.__name__, text


def _is_closed(annotation: Any) -> bool:
    return get_origin(annotation) is Literal or (
        isinstance(annotation, type) and issubclass(annotation, enum.Enum)
    )


def _closed_types_in(annotation: Any) -> Iterator[str]:
    """Each ``Literal`` and ``Enum`` in *annotation*, unless a union joins it with ``str``."""
    members = get_args(annotation)
    if _is_closed(annotation):
        yield str(annotation).replace("typing.", "") if members else annotation.__name__
        return
    joined_with_str = get_origin(annotation) in (Union, UnionType) and str in members
    for member in members:
        if not (joined_with_str and _is_closed(member)):
            yield from _closed_types_in(member)


def closed_fields(structs: Iterable[type[msgspec.Struct]]) -> Iterator[str]:
    for cls in structs:
        for field in msgspec.structs.fields(cls):
            for closed in _closed_types_in(field.type):
                yield f"{where(cls)}  {cls.__name__}.{field.name} accepts only {closed}"


def test_every_method_returns_a_type_with_to_dict() -> None:
    sdk_types = set(classes_defined_in(package_modules()))
    clients = {cls for cls in client_classes() if not issubclass(cls, Future)}
    problems = [
        problem
        for cls in client_classes()
        if cls in clients
        for function in public_methods(cls).values()
        for problem in return_problems(function, cls.__name__, sdk_types, clients)
    ]
    violations, stale = without_listed(Path(__file__), EXEMPT, problems)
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
    assert len(structs) > 100
    violations, stale = without_listed(
        Path(__file__), POSITIONAL_STRUCTS, positional_structs(structs)
    )
    enforce(
        RULE,
        violations,
        change="set kw_only=True on the struct, the way BackupModel does",
        exemption="add the struct and a reason to POSITIONAL_STRUCTS in this file",
        stale=stale,
    )


def test_no_struct_field_accepts_only_known_values() -> None:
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
    by_name: dict[str, _Color] = {}
    pair: tuple[str, Literal["Ready"]] = ("", "Ready")
    open_status: Literal["Ready"] | str = "Ready"
    one_or_many: str | list[_Color] = ""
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
    problems = return_problems(vars(_Things)[method], "_Things", {_Bare, _Complete}, set())
    assert [text.partition(" returns ")[2] for _, text in problems] == expected


def test_check_flags_a_plain_mapping() -> None:
    problems = dict(return_problems(vars(_Things)["mapping"], "_Things", set(), set()))
    assert "_Things.mapping" in problems


def test_check_tells_apart_two_classes_with_the_same_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    method = "class Things:\n    def get(self) -> Page: ...\n"
    lazy = "from __future__ import annotations\nfrom typing import TYPE_CHECKING\n"
    sources = {
        "__init__": "",
        "complete": "class Page:\n    def to_dict(self): ...\n",
        "bare": "class Page: ...\n",
        "exports": "from .complete import Page\n",
        "returns_complete": f"{lazy}if TYPE_CHECKING:\n    from .exports import Page\n{method}",
        "returns_bare": f"{lazy}if TYPE_CHECKING:\n    from .bare import Page\n{method}",
    }
    package = tmp_path / "same_name_models"
    package.mkdir()
    for name, source in sources.items():
        (package / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    modules = {name: importlib.import_module(f"same_name_models.{name}") for name in sources}
    sdk_types = {modules["complete"].Page, modules["bare"].Page}
    reported = {
        name: [key for key, _ in return_problems(modules[name].Things.get, name, sdk_types, set())]
        for name in ("returns_complete", "returns_bare")
    }
    assert reported == {"returns_complete": [], "returns_bare": ["Page"]}


def test_check_flags_a_struct_that_takes_positional_fields() -> None:
    assert [name for name, _ in positional_structs([_Positional, _Bare])] == ["_Positional"]


def test_check_flags_a_literal_and_an_enum() -> None:
    assert [text.split("  ")[1] for text in closed_fields([_Closed])] == [
        "_Closed.status accepts only Literal['Ready']",
        "_Closed.colors accepts only _Color",
        "_Closed.by_name accepts only _Color",
        "_Closed.pair accepts only Literal['Ready']",
        "_Closed.one_or_many accepts only _Color",
    ]
