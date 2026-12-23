"""Client attributes removed at 10.0.0, and the message that explains each one."""

from __future__ import annotations

from pinecone._internal.index_migration import MIGRATION_GUIDE

REMOVED_CLIENT_ATTRIBUTES: dict[str, str] = {
    "preview": (
        "the 2026-01.alpha preview surface graduated onto the client itself, so "
        "pc.preview.indexes is now pc.indexes, pc.preview.index(...) is now "
        "pc.index(...), and pc.preview.close() is now pc.close()"
    )
}
"""Each removed attribute, mapped to what replaced it."""


def removed_client_attribute_message(owner: str, name: str) -> str:
    """Build the guided message for a client attribute retired at 10.0.0.

    Shared by :class:`Pinecone` and
    :class:`~pinecone.async_client.AsyncPinecone` so both clients explain a
    removal in the same words.
    """
    return (
        f"{owner}.{name} was removed at 10.0.0: {REMOVED_CLIENT_ATTRIBUTES[name]}. "
        f"See {MIGRATION_GUIDE}."
    )
