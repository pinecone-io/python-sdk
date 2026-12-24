"""JSON encoding and decoding for request bodies and untyped responses, on msgspec.

``msgspec.json`` accepts more than these bodies may carry: it writes ``Decimal``,
``bytes``, ``set`` and ``timedelta`` values, integer and non-``str`` enum dict keys,
and integers of any size. :func:`dumps` refuses each of those with a
:exc:`JSONEncodeError`, so a request that could not be sent before is still refused
rather than sent with a value the server reads differently. It writes an aware
``datetime`` with a numeric UTC offset, ``+00:00`` for UTC where msgspec would write
``Z``.

:func:`loads` raises :exc:`JSONDecodeError`, a :exc:`json.JSONDecodeError`, for any
input it cannot read.

A body made only of ``str``, ``int``, ``float``, ``bool``, ``None``, ``dict``,
``list`` and ``tuple`` within those limits goes straight to msgspec after a scan that
compares types in C. Anything else is first rebuilt from builtins by a slower walk.
That walk writes a dict key whose type subclasses ``str``, such as a ``str`` enum
member, as its string, as :func:`json.dumps` does.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import uuid
from enum import Enum
from itertools import chain, compress
from typing import Any

import msgspec

from pinecone.errors.exceptions import PineconeTypeError, ResponseParsingError

__all__ = ["RECURSION_LIMIT", "JSONDecodeError", "JSONEncodeError", "dumps", "loads"]

_INT_MIN = -(2**63)
_INT_MAX = 2**64 - 1
_MAX_ENCODE_DEPTH = 254

RECURSION_LIMIT = "Recursion limit reached"

_LEAF_TYPES = frozenset({str, float, bool, type(None)})
_CONTAINER_TYPES = frozenset({dict, list, tuple})
_PLAIN_TYPES = _LEAF_TYPES | _CONTAINER_TYPES | {int}
_INTEGER_TYPES = frozenset({int, bool})
_STR_ONLY = frozenset({str})

_is_container = _CONTAINER_TYPES.__contains__
_is_dict = frozenset({dict}).__contains__
_is_sequence = frozenset({list, tuple}).__contains__
_is_int = frozenset({int}).__contains__
_is_str = frozenset({str}).__contains__

# A sequence longer than this is scanned on its own; shorter ones are scanned
# together with their siblings so a body of many small dicts and lists is not
# visited one container at a time.
_BATCH_SEQUENCE_MAX_LEN = 64


class JSONEncodeError(PineconeTypeError):
    """Raised by :func:`dumps` for a value, key or nesting depth it does not encode."""


class JSONDecodeError(ResponseParsingError, json.JSONDecodeError):
    """Raised by :func:`loads` for input that is not a JSON document it reads."""

    def __init__(self, msg: str, doc: str = "", pos: int = 0) -> None:
        json.JSONDecodeError.__init__(self, msg, doc, pos)
        self.message = self.args[0]
        self.cause = None


def dumps(obj: Any) -> bytes:
    """Return *obj* as compact JSON bytes, keys in insertion order.

    Raises:
        JSONEncodeError: If *obj* holds a value of a type this does not encode, a dict
            key that is not a ``str`` instance, an integer outside [-2**63, 2**64 - 1],
            a ``str`` that is not valid UTF-8, or containers nested more than 254 deep.
    """
    if not _scan_body(obj):
        obj = _to_plain(obj, 0)
    try:
        return msgspec.json.encode(obj)
    except UnicodeEncodeError as exc:
        raise JSONEncodeError("str is not valid UTF-8: surrogates not allowed") from exc


def loads(data: bytes | bytearray | memoryview | str) -> Any:
    """Return the Python value of the JSON document *data*.

    Raises:
        JSONDecodeError: If *data* is empty, malformed, not valid UTF-8, nested too
            deep to decode, or holds a number too large to read.
    """
    try:
        return msgspec.json.decode(data)
    except (ValueError, msgspec.DecodeError, RecursionError) as exc:
        raise JSONDecodeError(str(exc)) from exc


def _scan(values: Any, children: list[Any]) -> bool:
    """Return whether the items of *values* pass :func:`_scan_body`, collecting containers."""
    types = set(map(type, values))
    if not types <= _PLAIN_TYPES:
        return False
    if int in types:
        if types <= _INTEGER_TYPES:
            ints = values
        else:
            ints = list(compress(values, map(_is_int, map(type, values))))
        if min(ints) < _INT_MIN or max(ints) > _INT_MAX:
            return False
    if not types.isdisjoint(_CONTAINER_TYPES):
        children.extend(compress(values, map(_is_container, map(type, values))))
    return True


def _scan_body(obj: Any) -> bool:
    """Return whether msgspec writes *obj* exactly as :func:`dumps` must.

    True when *obj* is built only from builtin scalars, ``dict`` with ``str`` keys,
    ``list`` and ``tuple``, holds no integer outside the 64-bit range, and nests at
    most :data:`_MAX_ENCODE_DEPTH` containers deep. Walks one nesting level at a time,
    visiting a container held more than once in a level once, so a container that
    holds itself twice ends the walk at the depth limit instead of doubling each level.
    """
    kind = type(obj)
    if kind in _LEAF_TYPES:
        return True
    if kind is int:
        return bool(_INT_MIN <= obj <= _INT_MAX)
    if kind not in _CONTAINER_TYPES:
        return False
    level: list[Any] = [obj]
    depth = 0
    while level:
        depth += 1
        if depth > _MAX_ENCODE_DEPTH:
            return False
        children: list[Any] = []
        kinds = list(map(type, level))
        dicts = list(compress(level, map(_is_dict, kinds)))
        if dicts:
            key_types = set(map(type, chain.from_iterable(dicts)))
            if key_types and key_types != _STR_ONLY:
                return False
        sequences = list(compress(level, map(_is_sequence, kinds)))
        long_sequences = [seq for seq in sequences if len(seq) > _BATCH_SEQUENCE_MAX_LEN]
        if long_sequences:
            sequences = [seq for seq in sequences if len(seq) <= _BATCH_SEQUENCE_MAX_LEN]
        batch = list(chain(chain.from_iterable(map(dict.values, dicts)), *sequences))
        for values in (batch, *long_sequences):
            if not _scan(values, children):
                return False
        level = list(dict(zip(map(id, children), children, strict=True)).values())
    return True


def _to_plain(value: Any, depth: int) -> Any:
    """Return *value* rebuilt from builtins msgspec writes as :func:`dumps` must.

    Raises:
        JSONEncodeError: At the first value, in document order, that :func:`dumps`
            refuses.
    """
    kind = type(value)
    if kind is str:
        return _checked_str(value)
    if kind in _LEAF_TYPES:
        return value
    if kind is int:
        return _checked_int(value)
    if kind is datetime.time:
        if value.tzinfo is not None:
            raise JSONEncodeError("datetime.time must not have tzinfo set")
        return value
    if kind is datetime.datetime:
        offset = value.utcoffset()
        return value if offset is None else _format_datetime(value, offset)
    if kind is datetime.date or kind is uuid.UUID:
        return value
    if isinstance(value, Enum):
        return _to_plain(value.value, depth)
    if isinstance(value, str):
        return _checked_str(str.__str__(value))
    if isinstance(value, int):
        return _checked_int(int.__int__(value))
    if isinstance(value, dict):
        _enter(depth)
        result: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                if not isinstance(key, str):
                    raise JSONEncodeError("Dict key must be str")
                key = str.__str__(key)
            _checked_str(key)
            result[key] = _to_plain(item, depth + 1)
        return result
    if isinstance(value, list) or kind is tuple:
        _enter(depth)
        children: list[Any] = []
        if _scan(value, children) and not children:
            _checked_str("".join(compress(value, map(_is_str, map(type, value)))))
            return value if kind is list or kind is tuple else list(value)
        return [_to_plain(item, depth + 1) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        _enter(depth)
        return {
            field.name: _to_plain(getattr(value, field.name), depth + 1)
            for field in dataclasses.fields(value)
            if not field.name.startswith("_")
        }
    raise JSONEncodeError(f"Type is not JSON serializable: {_type_name(kind)}")


def _enter(depth: int) -> None:
    if depth >= _MAX_ENCODE_DEPTH:  # sdk-lint: allow value-list - the encoder's nesting limit
        raise JSONEncodeError(RECURSION_LIMIT)


def _checked_str(value: str) -> str:
    try:
        value.encode()
    except UnicodeEncodeError as exc:
        raise JSONEncodeError("str is not valid UTF-8: surrogates not allowed") from exc
    return value


def _checked_int(value: int) -> int:
    if (
        not _INT_MIN <= value <= _INT_MAX
    ):  # sdk-lint: allow value-list - the encoder's integer range
        raise JSONEncodeError("Integer exceeds 64-bit range")
    return value


def _format_datetime(value: datetime.datetime, offset: datetime.timedelta) -> str:
    """Return *value* in ISO 8601 with its UTC offset as ``+HH:MM``, ``+00:00`` for UTC.

    msgspec writes UTC as ``Z``. A datetime stored as a string must keep the spelling
    10.x and 11.0 sent, or a filter on it stops matching what they stored. As they
    did, it drops the offset's microseconds, then rounds to the nearest minute.
    """
    seconds = offset.days * 86400 + offset.seconds
    sign = "-" if seconds < 0 else "+"
    hours, minutes = divmod((abs(seconds) + 30) // 60, 60)
    return f"{value.replace(tzinfo=None).isoformat()}{sign}{hours:02d}:{minutes:02d}"


def _type_name(kind: type) -> str:
    """Return how the interpreter names *kind*: ``set``, ``decimal.Decimal``, ``MyClass``."""
    if kind.__module__ == "builtins" or kind.__flags__ & (1 << 9):
        return kind.__name__
    return f"{kind.__module__}.{kind.__name__}"
