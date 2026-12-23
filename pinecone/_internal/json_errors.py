"""Names the value that made :func:`pinecone._internal.json_codec.dumps` refuse a body.

``dumps`` says which limit was broken, but not where. :func:`locate_unencodable` walks
the refused body and returns the path of the first value at fault.
"""

from __future__ import annotations

import dataclasses
import datetime
import uuid
from enum import Enum
from typing import Any

JSON_INT_MIN = -(2**63)
JSON_INT_MAX = 2**64 - 1
"""The encoder accepts a signed 64-bit minimum through an unsigned 64-bit maximum."""

ENCODE_WALK_MAX_DEPTH = 256
"""The encoder refuses anything nested past 254 levels, so past this depth no value is at fault."""

TOO_DEEP_REASON = "it nests dicts and lists more than 254 levels deep. Flatten the structure"

_VALUE_REPR_MAX_LEN = 60

_STRING_ENCODED_TYPES = (datetime.datetime, datetime.date, datetime.time, uuid.UUID)
"""Types the encoder writes as strings. It refuses one of them: a ``time`` with a ``tzinfo``."""


def _clip_repr(value: Any) -> str:
    try:
        text = repr(value)
    except Exception:
        return "<unrenderable>"
    if len(text) > _VALUE_REPR_MAX_LEN:
        return text[:_VALUE_REPR_MAX_LEN] + "..."
    return text


def _is_valid_utf8(value: str) -> bool:
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return True


def _describe_int(value: int) -> str:
    """Render *value* for a diagnostic without tripping over its own size.

    ``str()`` on an integer wider than ``sys.get_int_max_str_digits()`` raises,
    so an absurd value would otherwise turn its own error message into a second
    error. ``bit_length`` has no such limit.
    """
    try:
        text = str(value)
    except ValueError:
        return f"<{value.bit_length()}-bit integer>"
    if len(text) > _VALUE_REPR_MAX_LEN:
        return f"{text[:_VALUE_REPR_MAX_LEN]}... ({len(text)} digits)"
    return text


def wrapped_fields(value: Any, path: str) -> list[tuple[Any, str]] | None:
    """Return what the encoder writes in place of a dataclass or enum, as ``(value, path)``.

    The encoder writes a dataclass as an object of its fields not starting with ``_``
    and an enum member as its value, so a walk that names a bad value enters both: one
    refused or written as ``null`` inside is reported at its own path. ``None`` for any
    other value.
    """
    if isinstance(value, Enum):
        return [(value.value, path)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            (getattr(value, field.name), f"{path}.{field.name}" if path else field.name)
            for field in dataclasses.fields(value)
            if not field.name.startswith("_")
        ]
    return None


class _DictKey:
    """A dict key waiting its turn in the walk, just before the value it names."""

    __slots__ = ("key",)

    def __init__(self, key: Any) -> None:
        self.key = key


def locate_unencodable(body: Any, path_prefix: str = "") -> tuple[str, str] | None:
    """Find the value in *body* that the encoder refused, as ``(path, reason)``.

    Depth-first in document order, so the reported path is the first offender a
    reader would find by eye. Iterative rather than recursive: a body deep
    enough to trip the encoder's nesting limit would also overflow a recursive
    walk, turning one diagnostic into a ``RecursionError``. Returns ``None`` when
    the cause cannot be pinned to a single value (nesting depth, or an encoder
    rejection this walk does not model).

    *path_prefix* locates *body* within the request the caller made, for
    encoders that serialize one piece at a time: an NDJSON line is its own
    encode call, but only ``records[2].x`` is actionable.

    Only ever called after the encoder has already failed, so its cost
    stays off the success path entirely.
    """
    stack: list[tuple[Any, str, int]] = [(body, path_prefix, 0)]
    while stack:
        value, path, depth = stack.pop()
        if depth > ENCODE_WALK_MAX_DEPTH:
            return None
        where = path or "<body>"
        if value is None or type(value) in (bool, float):
            continue
        if isinstance(value, Enum):
            stack.append((value.value, path, depth + 1))
            continue
        if isinstance(value, str):
            if not _is_valid_utf8(value):
                return where, f"string {_clip_repr(value)} is not valid UTF-8"
            continue
        if type(value) is datetime.time and value.tzinfo is not None:
            return where, (
                "a time with a tzinfo is not JSON-serializable. Remove the tzinfo, or "
                "convert the time to a str first"
            )
        if type(value) in _STRING_ENCODED_TYPES:
            continue
        if isinstance(value, int):
            if not JSON_INT_MIN <= value <= JSON_INT_MAX:
                return where, (
                    f"integer {_describe_int(value)} is outside the range JSON encoding "
                    f"supports ({JSON_INT_MIN} to {JSON_INT_MAX}). Send it as a "
                    f"string, or use a value within that range"
                )
            continue
        if isinstance(value, _DictKey):
            key = value.key
            if not isinstance(key, str):
                return where, (
                    f"dict key {_clip_repr(key)} is not a string. JSON object keys must be strings"
                )
            if not _is_valid_utf8(key):
                return where, f"dict key {_clip_repr(key)} is not valid UTF-8"
            continue
        if isinstance(value, dict):
            for key, item in reversed(list(value.items())):
                if isinstance(key, str):
                    name = str.__str__(key)
                    child = f"{path}.{name}" if path else name or '""'
                    stack.append((item, child, depth + 1))
                stack.append((_DictKey(key), path, depth))
            continue
        if isinstance(value, list) or type(value) is tuple:
            stack.extend(
                (value[index], f"{path}[{index}]", depth + 1)
                for index in reversed(range(len(value)))
            )
            continue
        wrapped = wrapped_fields(value, path)
        if wrapped is not None:
            stack.extend((item, child, depth + 1) for item, child in reversed(wrapped))
            continue
        return where, (
            f"value of type {type(value).__name__} is not JSON-serializable. Convert it "
            f"to a str, int, float, bool, list, dict, or None first"
        )
    return None
