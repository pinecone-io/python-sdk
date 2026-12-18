"""Shared decoding helpers for adapter modules.

Every helper here reads unknown response values the way
:mod:`pinecone._internal.adapters._open` describes: when the closed types
reject a response, the decode is retried once with the values they cannot
represent removed. A response that names nothing unknown never pays for the
retry.
"""

from __future__ import annotations

import inspect
from typing import Any, TypeVar, overload

import msgspec

from pinecone._internal.adapters._open import drop_unknown_values
from pinecone._internal.json_codec import JSONDecodeError, loads
from pinecone.errors.exceptions import ResponseParsingError

T = TypeVar("T")

_DECODE_ERRORS = (msgspec.ValidationError, msgspec.DecodeError)


def _type_name(type: Any) -> str:
    return type.__name__ if inspect.isclass(type) else str(type)


def _parsing_error(type: Any, exc: Exception) -> ResponseParsingError:
    return ResponseParsingError(
        f"Failed to parse API response as {_type_name(type)}: {exc}",
        cause=exc,
    )


def _retry_open(obj: Any, type: Any, first_error: Exception, *, strict: bool) -> Any:
    opened, changed = drop_unknown_values(obj, type)
    if not changed:
        raise _parsing_error(type, first_error) from first_error
    try:
        return msgspec.convert(opened, type, strict=strict)
    except _DECODE_ERRORS as exc:
        raise _parsing_error(type, exc) from exc


def _decode(data: bytes, type: type[T], *, strict: bool) -> T:
    try:
        return msgspec.json.decode(data, type=type, strict=strict)
    except _DECODE_ERRORS as exc:
        try:
            obj = loads(data)
        except JSONDecodeError:
            raise _parsing_error(type, exc) from exc
        result: T = _retry_open(obj, type, exc, strict=strict)
        return result


def decode_response(data: bytes, type: type[T]) -> T:
    """Decode *data* as JSON into an instance of *type*, wrapping decode errors.

    Args:
        data (bytes): Raw JSON bytes from the API response.
        type (type[T]): The target msgspec-decodable type to decode into.

    Returns:
        T: Decoded instance of ``type``.

    Raises:
        ResponseParsingError: If *data* cannot be decoded into *type*, even
            with the values it cannot represent removed.
    """
    return _decode(data, type, strict=True)


def decode_response_lax(data: bytes, type: type[T]) -> T:
    """Like :func:`decode_response` but with ``strict=False`` for lenient type coercion.

    Use when the API returns a string-encoded value for a field typed as a
    numeric type (e.g. ``record_count: "0"`` instead of ``0``).  msgspec will
    coerce the string to the declared type automatically.

    Raises:
        ResponseParsingError: If *data* cannot be decoded into *type*.
    """
    return _decode(data, type, strict=False)


@overload
def convert_response(obj: Any, type: type[T]) -> T: ...
@overload
def convert_response(obj: Any, type: Any) -> Any: ...
def convert_response(obj: Any, type: Any) -> Any:
    """Convert a Python object into an instance of *type*, wrapping errors.

    Raises:
        ResponseParsingError: If *obj* cannot be converted into *type*, even
            with the values it cannot represent removed.
    """
    try:
        return msgspec.convert(obj, type)
    except _DECODE_ERRORS as exc:
        return _retry_open(obj, type, exc, strict=True)
