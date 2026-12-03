"""Type-driven unknown-field and unknown-value fuzzing for response models (C6).

Both mutations walk a JSON value alongside its msgspec target type, so they
touch only what a newer server could really send:

- :func:`with_unknown_fields` adds a key no model declares to every object
  the type decodes as a struct, at every depth. Free-form maps (``tags``,
  ``metadata``, schema ``fields``) are left alone: a new key there is data,
  not an unknown field.
- :func:`closed_positions` lists every place the type is closed — a tagged
  union's tag, an ``Enum``, a ``Literal`` — and :func:`with_unknown_value`
  replaces the value at one of them with a value no SDK version knows.

:func:`synthesize` builds a payload for any model from its type, so the
fuzz reaches models no conformance fixture covers.
"""

from __future__ import annotations

import datetime
import enum
import types
import uuid
from collections.abc import Iterator
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import msgspec

UNKNOWN_KEY = "zz_fuzz_unknown_field"
UNKNOWN_KEY_VALUE: Any = {"nested": [1, "x", None, {"deeper": True}]}
UNKNOWN_VALUE = "zz_fuzz_unknown_value"

Path = tuple[Any, ...]


class NotJSONError(TypeError):
    """The type holds a client-side value, such as an exception, that no response carries."""


_UNIONS: tuple[Any, ...] = (Union, types.UnionType)
_SEQUENCES: tuple[Any, ...] = (list, tuple, set, frozenset)


def _unwrap(tp: Any) -> Any:
    while get_origin(tp) is Annotated:
        tp = get_args(tp)[0]
    return tp


def _is_struct(tp: Any) -> bool:
    return isinstance(tp, type) and issubclass(tp, msgspec.Struct)


def _tag(tp: Any) -> tuple[str, Any] | None:
    config = tp.__struct_config__
    if config.tag is None or config.tag_field is None:
        return None
    return config.tag_field, config.tag


def _members(tp: Any) -> list[Any]:
    return [_unwrap(m) for m in get_args(tp) if m is not type(None)]


def _pick_member(value: Any, tp: Any) -> Any:
    members = _members(tp)
    if isinstance(value, dict):
        for member in members:
            tag = _tag(member) if _is_struct(member) else None
            if tag is not None and value.get(tag[0]) == tag[1]:
                return member
        for member in members:
            if _is_struct(member) and _tag(member) is None:
                return member
            if get_origin(member) is dict or member is dict:
                return member
        return None
    if isinstance(value, list):
        return next((m for m in members if get_origin(m) in _SEQUENCES), None)
    if isinstance(value, str):
        return next(
            (
                m
                for m in members
                if get_origin(m) is Literal or (isinstance(m, type) and issubclass(m, enum.Enum))
            ),
            None,
        )
    return None


def with_unknown_fields(value: Any, tp: Any) -> Any:
    """Return *value* with an unknown key added to every struct-typed object."""
    tp = _unwrap(tp)
    if value is None or tp is Any:
        return value
    origin = get_origin(tp)
    if origin in _UNIONS:
        member = _pick_member(value, tp)
        return value if member is None else with_unknown_fields(value, member)
    if _is_struct(tp) and isinstance(value, dict):
        out = dict(value)
        for field in msgspec.structs.fields(tp):
            if field.encode_name in out:
                out[field.encode_name] = with_unknown_fields(out[field.encode_name], field.type)
        out[UNKNOWN_KEY] = UNKNOWN_KEY_VALUE
        return out
    if origin in _SEQUENCES and isinstance(value, list) and get_args(tp):
        item = get_args(tp)[0]
        return [with_unknown_fields(v, item) for v in value]
    if origin is dict and isinstance(value, dict) and len(get_args(tp)) == 2:
        item = get_args(tp)[1]
        return {k: with_unknown_fields(v, item) for k, v in value.items()}
    return value


def closed_positions(value: Any, tp: Any, path: Path = ()) -> Iterator[Path]:
    """Yield the path of every value in *value* that a closed type decodes."""
    tp = _unwrap(tp)
    if value is None or tp is Any:
        return
    origin = get_origin(tp)
    if origin in _UNIONS:
        member = _pick_member(value, tp)
        if member is None:
            return
        tags = [m for m in _members(tp) if _is_struct(m) and _tag(m) is not None]
        if tags and isinstance(value, dict):
            yield (*path, _tag(tags[0])[0])  # type: ignore[index]
        yield from closed_positions(value, member, path)
        return
    if _is_struct(tp) and isinstance(value, dict):
        for field in msgspec.structs.fields(tp):
            if field.encode_name in value:
                yield from closed_positions(
                    value[field.encode_name], field.type, (*path, field.encode_name)
                )
        return
    if origin in _SEQUENCES and isinstance(value, list) and get_args(tp):
        for i, v in enumerate(value):
            yield from closed_positions(v, get_args(tp)[0], (*path, i))
        return
    if origin is dict and isinstance(value, dict) and len(get_args(tp)) == 2:
        for k, v in value.items():
            yield from closed_positions(v, get_args(tp)[1], (*path, k))
        return
    closed = origin is Literal or (isinstance(tp, type) and issubclass(tp, enum.Enum))
    if closed and isinstance(value, str):
        yield path


def with_unknown_value(value: Any, path: Path) -> Any:
    """Return a copy of *value* with the string at *path* replaced by an unknown one."""
    if not path:
        return UNKNOWN_VALUE
    head, *rest = path
    if isinstance(value, list):
        out_list = list(value)
        out_list[head] = with_unknown_value(value[head], tuple(rest))
        return out_list
    out = dict(value)
    out[head] = with_unknown_value(value[head], tuple(rest))
    return out


def synthesize(tp: Any, depth: int = 0) -> Any:
    """Build a JSON value that decodes as *tp*, filling every field, optional ones included."""
    tp = _unwrap(tp)
    if tp is Any or tp is object:
        return {"any": 1}
    if tp is type(None):
        return None
    origin = get_origin(tp)
    if origin in _UNIONS:
        members = _members(tp)
        if depth > 6 and type(None) in get_args(tp):
            return None
        return synthesize(members[0], depth + 1)
    if origin is Literal:
        return get_args(tp)[0]
    if _is_struct(tp):
        out: dict[str, Any] = {}
        tag = _tag(tp)
        if tag is not None:
            out[tag[0]] = tag[1]
        for field in msgspec.structs.fields(tp):
            if depth > 6 and not field.required:
                continue
            try:
                out[field.encode_name] = synthesize(field.type, depth + 1)
            except NotJSONError:
                if field.required:
                    raise
        return out
    if origin in _SEQUENCES or tp in _SEQUENCES:
        args = get_args(tp)
        if depth > 6 or not args:
            return []
        return [synthesize(args[0], depth + 1)]
    if origin is dict or tp is dict:
        args = get_args(tp)
        if depth > 6 or len(args) != 2:
            return {}
        return {"k": synthesize(args[1], depth + 1)}
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return next(iter(tp)).value
    if tp is bool:
        return True
    if isinstance(tp, type) and issubclass(tp, int):
        return 1
    if tp is float:
        return 0.5
    if tp is str:
        return "s"
    if tp is bytes or tp is bytearray:
        return "YQ=="
    if tp is datetime.datetime:
        return "2026-10-01T00:00:00Z"
    if tp is datetime.date:
        return "2026-10-01"
    if tp is uuid.UUID:
        return "00000000-0000-0000-0000-000000000001"
    if tp is msgspec.Raw:
        return {"raw": 1}
    raise NotJSONError(f"no JSON value decodes as {tp!r}")
