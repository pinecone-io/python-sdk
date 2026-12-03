"""Read response values this SDK version does not know, instead of failing.

The API adds variants to its tagged unions and values to its enums without a
new API version: an index schema field ``type``, a ``deployment_type``, a
read-capacity ``mode``, an assistant content block ``type``. A closed msgspec
type rejects the whole response when one appears. :func:`drop_unknown_values`
walks a decoded JSON value alongside its target type and removes only what the
type cannot represent, so the rest of the response still decodes:

- a value naming an unknown variant or enum member reads as ``None`` where the
  field accepts ``None``, and is left out of the response otherwise;
- an unknown item in a list, or an unknown value in a map (such as a schema
  field), is skipped, and the other items are kept;
- a required field that cannot be represented makes its whole enclosing value
  unknown in turn, up to the nearest place that can drop it.

Unknown object keys need no handling here: msgspec ignores them already.
"""

from __future__ import annotations

import enum
import logging
import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import msgspec

_logger = logging.getLogger(__name__)

_UNKNOWN: Any = object()

_UNION_ORIGINS: tuple[Any, ...] = (Union, types.UnionType)
_LIST_ORIGINS: tuple[Any, ...] = (list, tuple, set, frozenset)


def drop_unknown_values(obj: Any, target: Any) -> tuple[Any, bool]:
    """Return *obj* with every value *target* cannot represent removed.

    Returns:
        A ``(value, changed)`` pair. *value* is a new object wherever something
        was removed; *obj* itself is never mutated. *changed* is ``False``
        when nothing was unknown, so retrying the decode would fail the same
        way, and also when the top-level value itself is unknown.
    """
    result = _walk(obj, target)
    if result is _UNKNOWN:
        return obj, False
    return result, result is not obj


def _allows_none(tp: Any) -> bool:
    tp = _unwrap(tp)
    if tp is Any or tp is None or tp is type(None):
        return True
    return get_origin(tp) in _UNION_ORIGINS and type(None) in get_args(tp)


def _unwrap(tp: Any) -> Any:
    while get_origin(tp) is Annotated:
        tp = get_args(tp)[0]
    return tp


def _is_struct(tp: Any) -> bool:
    return isinstance(tp, type) and issubclass(tp, msgspec.Struct)


def _tag_of(tp: Any) -> tuple[str, Any] | None:
    config = tp.__struct_config__
    if config.tag is None or config.tag_field is None:
        return None
    return config.tag_field, config.tag


def _walk(value: Any, tp: Any) -> Any:
    tp = _unwrap(tp)
    if value is None or tp is Any:
        return value
    origin = get_origin(tp)
    if origin in _UNION_ORIGINS:
        return _walk_union(value, get_args(tp))
    if _is_struct(tp):
        return _walk_struct(value, tp)
    if origin in _LIST_ORIGINS:
        return _walk_list(value, get_args(tp))
    if origin is dict:
        return _walk_dict(value, get_args(tp))
    if origin is Literal:
        if isinstance(value, (str, int)) and value not in get_args(tp):
            _logger.debug("Reading unknown value %r as absent", value)
            return _UNKNOWN
        return value
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        if isinstance(value, (str, int)) and value not in {m.value for m in tp}:
            _logger.debug("Reading unknown %s value %r as absent", tp.__name__, value)
            return _UNKNOWN
        return value
    return value


def _walk_union(value: Any, members: tuple[Any, ...]) -> Any:
    members = tuple(_unwrap(m) for m in members if m is not type(None))
    tags = {_tag_of(m): m for m in members if _is_struct(m) and _tag_of(m) is not None}
    tag_field = next(iter(tags))[0] if tags else None  # type: ignore[index]
    if tag_field is not None and isinstance(value, dict) and tag_field in value:
        member = tags.get((tag_field, value.get(tag_field)))
        if member is not None:
            return _walk_struct(value, member)
        _logger.debug("Reading unknown %s %r as absent", tag_field, value.get(tag_field))
        return _UNKNOWN
    for member in members:
        if _matches_kind(value, member):
            return _walk(value, member)
    return value


def _matches_kind(value: Any, tp: Any) -> bool:
    origin = get_origin(tp)
    if isinstance(value, dict):
        return _is_struct(tp) or origin is dict or tp is dict
    if isinstance(value, list):
        return origin in _LIST_ORIGINS or tp in _LIST_ORIGINS
    if isinstance(value, str):
        return origin is Literal or (isinstance(tp, type) and issubclass(tp, enum.Enum))
    return False


def _walk_struct(value: Any, tp: type[msgspec.Struct]) -> Any:
    if not isinstance(value, dict):
        return value
    tag = _tag_of(tp)
    if tag is not None and tag[0] in value and value[tag[0]] != tag[1]:
        _logger.debug("Reading unknown %s %r as absent", tag[0], value[tag[0]])
        return _UNKNOWN
    out: dict[str, Any] | None = None
    for field in msgspec.structs.fields(tp):
        key = field.encode_name
        if key not in value:
            continue
        new = _walk(value[key], field.type)
        if new is value[key]:
            continue
        if out is None:
            out = dict(value)
        if new is not _UNKNOWN:
            out[key] = new
        elif _allows_none(field.type):
            out[key] = None
        elif not field.required:
            del out[key]
        else:
            return _UNKNOWN
    return value if out is None else out


def _walk_list(value: Any, args: tuple[Any, ...]) -> Any:
    if not isinstance(value, list) or not args:
        return value
    item_type = args[0]
    items = [_walk(item, item_type) for item in value]
    if all(new is old for new, old in zip(items, value, strict=True)):
        return value
    return [item for item in items if item is not _UNKNOWN]


def _walk_dict(value: Any, args: tuple[Any, ...]) -> Any:
    if not isinstance(value, dict) or len(args) != 2:
        return value
    out = {key: _walk(item, args[1]) for key, item in value.items()}
    if all(out[key] is item for key, item in value.items()):
        return value
    return {key: item for key, item in out.items() if item is not _UNKNOWN}
