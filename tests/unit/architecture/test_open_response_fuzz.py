"""Every response model decodes unknown fields and unknown enum values (C6).

The models come from walking the package, not from a list: every
``msgspec.Struct`` defined under ``pinecone`` except request bodies and the
few structs no JSON can decode into (they hold an ``Exception``). Each is
fuzzed through ``decode_response``, the decode every adapter uses, with a
payload synthesized from its own type. The spec-shaped fixtures of the
conformance suite get the same two mutations in ``assert_roundtrip``.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
from collections.abc import Iterator
from typing import Any, get_args, get_origin

import msgspec
import pytest

import pinecone
from pinecone._internal.adapters._decode import decode_response
from pinecone._internal.adapters.inference_adapter import InferenceAdapter
from pinecone.models.inference.embed import EmbeddingsList
from tests.unit.architecture._rules import RULES
from tests.unit.json_reference import reference_dumps
from tests.unit.open_fuzz import (
    UNKNOWN_KEY,
    NotJSONError,
    closed_positions,
    synthesize,
    with_unknown_fields,
    with_unknown_value,
)

RULE = RULES["6"]


def _all_structs() -> dict[str, type[msgspec.Struct]]:
    for module in pkgutil.walk_packages(pinecone.__path__, "pinecone."):
        if module.name.split(".")[-1] == "_grpc":
            continue
        importlib.import_module(module.name)

    def subclasses(cls: type[Any]) -> Iterator[type[Any]]:
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    return {
        f"{cls.__module__}.{cls.__qualname__}": cls
        for cls in subclasses(msgspec.Struct)
        if cls.__module__.startswith("pinecone.")
    }


def _is_request_only(cls: type[msgspec.Struct]) -> bool:
    return (
        cls.__name__.endswith(("Request", "Input")) or cls.__struct_config__.forbid_unknown_fields
    )


def _decodes_from_json(cls: type[msgspec.Struct]) -> bool:
    try:
        synthesize(cls)
    except NotJSONError:
        return False
    return True


ALL_STRUCTS = _all_structs()
RESPONSE_MODELS = {
    name: cls
    for name, cls in sorted(ALL_STRUCTS.items())
    if not _is_request_only(cls) and _decodes_from_json(cls)
}
REQUEST_ONLY = {name: cls for name, cls in ALL_STRUCTS.items() if _is_request_only(cls)}


def _struct_types_in(tp: Any) -> Iterator[type[msgspec.Struct]]:
    if isinstance(tp, type) and issubclass(tp, msgspec.Struct):
        yield tp
        return
    for arg in get_args(tp):
        yield from _struct_types_in(arg)
    origin = get_origin(tp)
    if origin is not None and isinstance(origin, type) and issubclass(origin, msgspec.Struct):
        yield origin


def _reachable(roots: dict[str, type[msgspec.Struct]]) -> set[type[msgspec.Struct]]:
    seen: set[type[msgspec.Struct]] = set()
    stack = list(roots.values())
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        for field in msgspec.structs.fields(cls):
            stack.extend(_struct_types_in(field.type))
    return seen


ADAPTER_DECODED: dict[type[msgspec.Struct], Any] = {
    EmbeddingsList: InferenceAdapter.to_embeddings_list,
}


def _payload(model: type[msgspec.Struct]) -> Any:
    payload = synthesize(model)
    if model is EmbeddingsList:
        payload["vector_type"] = "dense"
    return payload


def _decode(payload: Any, model: type[msgspec.Struct]) -> Any:
    decode = ADAPTER_DECODED.get(model)
    data = reference_dumps(payload)
    result = decode(data) if decode is not None else decode_response(data, model)
    return json.loads(msgspec.json.encode(result))


def test_the_walk_finds_the_response_models() -> None:
    assert len(RESPONSE_MODELS) > 150
    names = {cls.__name__ for cls in RESPONSE_MODELS.values()}
    assert {"IndexModel", "BackupModel", "APIKeyModel", "QueryResponse", "ChatResponse"} <= names


def test_request_only_models_are_not_part_of_any_response() -> None:
    reached = _reachable(RESPONSE_MODELS)

    assert {f"{c.__module__}.{c.__qualname__}" for c in reached} & set(REQUEST_ONLY) == set()


@pytest.mark.parametrize("name", list(RESPONSE_MODELS))
def test_unknown_fields_change_nothing(name: str) -> None:
    model = RESPONSE_MODELS[name]
    payload = _payload(model)
    mutated = with_unknown_fields(payload, model)
    assert reference_dumps(mutated).count(UNKNOWN_KEY.encode()) >= 1

    assert _decode(mutated, model) == _decode(payload, model)


def _cases() -> Iterator[Any]:
    for name, model in RESPONSE_MODELS.items():
        payload = _payload(model)
        for path in closed_positions(payload, model):
            yield pytest.param(name, path, id=f"{name}:{'.'.join(map(str, path))}")


@pytest.mark.parametrize(("name", "path"), list(_cases()))
def test_an_unknown_enum_or_variant_value_still_decodes(name: str, path: tuple[Any, ...]) -> None:
    model = RESPONSE_MODELS[name]
    payload = with_unknown_fields(_payload(model), model)

    _decode(with_unknown_value(payload, path), model)
