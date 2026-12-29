"""JSON encoding and decoding for request bodies and responses.

REST request bodies are encoded here and REST responses are decoded here, by wrapping the
standard library's :mod:`json`. The exception is ``query_namespaces`` on ``Index`` and
``IndexAsyncio``, which decodes its responses with :mod:`json` directly.
"""

from __future__ import annotations

import math
from json import JSONDecodeError, JSONDecoder, JSONEncoder
from typing import Any, NoReturn

__all__ = ["JSONDecodeError", "dumps", "loads"]


def _refuse_constant(token: str) -> NoReturn:
    raise ValueError(f"{token} is not valid JSON")


# Compact separators and raw UTF-8 keep bodies small: requests have a size limit.
_encoder = JSONEncoder(separators=(",", ":"), ensure_ascii=False, allow_nan=False)
_decoder = JSONDecoder(parse_constant=_refuse_constant)


def _non_finite_to_none(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {key: _non_finite_to_none(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_non_finite_to_none(value) for value in obj]
    return obj


def _encode(obj: Any) -> str:
    try:
        return _encoder.encode(obj)
    except ValueError:
        return _encoder.encode(_non_finite_to_none(obj))


def dumps(obj: Any) -> bytes:
    """Return *obj* as compact UTF-8 JSON, keys in insertion order.

    ``NaN`` and infinity are written as ``null``, because JSON has no form for them.

    Raises:
        TypeError: If *obj* holds a value or dict key JSON has no form for, a ``str``
            that is not valid UTF-8, or containers that are cyclic or nested too deep.
    """
    try:
        return _encode(obj).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise TypeError(f"Value is not JSON serializable: {exc}") from exc


def loads(data: bytes | bytearray | memoryview | str) -> Any:
    """Return the Python value of the JSON document *data*.

    Raises:
        JSONDecodeError: If *data* is empty, malformed, not valid UTF-8, or nested too
            deep, or if it holds ``NaN``, ``Infinity`` or an integer too long to read.
    """
    try:
        return _decoder.decode(data if isinstance(data, str) else str(data, "utf-8"))
    except JSONDecodeError:
        raise
    except (ValueError, RecursionError) as exc:
        raise JSONDecodeError(str(exc), "", 0) from exc
