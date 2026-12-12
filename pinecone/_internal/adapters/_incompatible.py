"""Decode the ``incompatible_*`` lists of 2026-10 list responses."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

import msgspec

from pinecone.models.incompatible import IncompatibleResource

T = TypeVar("T", bound=IncompatibleResource)

_logger = logging.getLogger(__name__)

_OPTIONAL_FIELDS = ("minimum_api_version", "preview_api_version", "message")


def pop_incompatible(
    obj: dict[str, Any],
    key: str,
    item_type: type[T],
    *,
    legacy_key: str | None = None,
) -> list[T]:
    """Remove *key* from *obj* and decode its entries one at a time. Never raises.

    The list is decoded apart from the rest of the response, so nothing in it
    can fail the resources the response does describe. An entry needs only a
    non-empty string identifier; an optional field of the wrong type is
    dropped rather than the entry, so a resource is never hidden from
    ``incompatible`` by a server-side formatting change. Entries with no
    identifier (``null``, ``{}``) are left out. A missing or ``null`` list,
    or one that is not a JSON array, reads as empty. Until the server renames
    it, production sends some lists under *legacy_key*, which is read when
    *key* is missing or ``null``.
    """
    raw = obj.pop(key, None)
    legacy = obj.pop(legacy_key, None) if legacy_key is not None else None
    if raw is None:
        raw, key = legacy, legacy_key or key
    if raw is None:
        return []
    if not isinstance(raw, list):
        _logger.debug("Ignoring %s: expected a list, got %s", key, type(raw).__name__)
        return []
    return [entry for entry in (_entry(item, item_type) for item in raw) if entry is not None]


def _entry(item: Any, item_type: type[T]) -> T | None:
    if not isinstance(item, dict):
        return None
    identifier = item.get(item_type._id_field)
    if not isinstance(identifier, str) or not identifier:
        return None
    try:
        return msgspec.convert(item, item_type)
    except (msgspec.ValidationError, TypeError):
        pass
    kept: dict[str, Any] = {item_type._id_field: identifier}
    for field in _OPTIONAL_FIELDS:
        value = item.get(field)
        if isinstance(value, str):
            kept[field] = value
    return msgspec.convert(kept, item_type)
