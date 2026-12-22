"""Asynchronous client implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pinecone.async_client.async_index import AsyncIndex
from pinecone.async_client.pinecone import AsyncPinecone

if TYPE_CHECKING:
    from pinecone.async_client.collections import AsyncCollections

__all__ = ["AsyncCollections", "AsyncIndex", "AsyncPinecone"]


def __getattr__(name: str) -> Any:
    """Load ``AsyncCollections`` on first access, so importing a client loads no resource."""
    if name == "AsyncCollections":
        from pinecone.async_client.collections import AsyncCollections

        return AsyncCollections
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
