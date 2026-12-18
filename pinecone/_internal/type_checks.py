"""Type checks shared by the document request models.

Kept apart from :mod:`pinecone._internal.validation`, which imports ``httpx``, so the
score_by clause classes stay importable without the HTTP transport.
"""

from __future__ import annotations

import numbers
from typing import Any

from pinecone.errors.exceptions import PineconeTypeError


def is_bool(value: Any) -> bool:
    """Return whether *value* is a ``bool`` or an array scalar of boolean dtype."""
    return isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b"


def type_error_message(label: str, expected: str, value: Any) -> str:
    """Return ``"<label> must be <expected>, not <type> (<value>)."``, naming bools as such."""
    hint = "; booleans are not accepted" if is_bool(value) else ""
    return f"{label} must be {expected}, not {type(value).__name__} ({value!r}){hint}."


def as_integer(label: str, value: Any) -> int:
    """Return *value* as an ``int``, or raise PineconeTypeError if it is a bool or not an integer.

    Any :class:`numbers.Integral` is accepted, so integer scalars from array libraries
    work without the SDK importing them.
    """
    if is_bool(value) or not isinstance(value, numbers.Integral):
        raise PineconeTypeError(type_error_message(label, "an integer", value))
    return int(value)
