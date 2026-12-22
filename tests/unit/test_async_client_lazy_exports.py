"""``AsyncCollections`` is still importable from ``pinecone.async_client``."""

from __future__ import annotations

import pytest

import pinecone.async_client
from pinecone.async_client.collections import AsyncCollections


def test_async_collections_is_the_same_class() -> None:
    from pinecone.async_client import AsyncCollections as FromPackage

    assert FromPackage is AsyncCollections
    assert "AsyncCollections" in dir(pinecone.async_client)


def test_an_unknown_name_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'AsyncNothing'"):
        pinecone.async_client.AsyncNothing
