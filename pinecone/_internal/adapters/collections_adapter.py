"""Adapter for Collections API responses."""

from __future__ import annotations

import msgspec

from pinecone._internal.adapters._decode import convert_response, decode_response
from pinecone._internal.adapters._incompatible import pop_incompatible
from pinecone._internal.incompatible_warning import warn_incompatible
from pinecone.models.collections.list import CollectionList
from pinecone.models.collections.model import CollectionModel
from pinecone.models.incompatible import IncompatibleCollection


class _CollectionListEnvelope(msgspec.Struct, kw_only=True):
    """Internal envelope for the list-collections response."""

    collections: list[CollectionModel] = []
    incompatible_collections: list[IncompatibleCollection] = []


class CollectionsAdapter:
    """Transforms raw API JSON into CollectionModel / CollectionList instances."""

    @staticmethod
    def to_collection(data: bytes) -> CollectionModel:
        """Decode raw JSON bytes into a CollectionModel."""
        return decode_response(data, CollectionModel)

    @staticmethod
    def to_collection_list(data: bytes) -> CollectionList:
        """Decode raw JSON bytes from a list-collections response into a CollectionList."""
        obj = decode_response(data, dict)
        incompatible = pop_incompatible(obj, "incompatible_collections", IncompatibleCollection)
        envelope = convert_response(obj, _CollectionListEnvelope)
        warn_incompatible("collections", incompatible)
        return CollectionList(envelope.collections, incompatible=incompatible)

    @staticmethod
    def to_incompatible_collection_list(data: bytes) -> list[IncompatibleCollection]:
        """Decode the ``incompatible_collections`` of a list-collections response, without warning.

        Raises:
            ResponseParsingError: If the response is not a JSON object.
        """
        obj = decode_response(data, dict)
        return pop_incompatible(obj, "incompatible_collections", IncompatibleCollection)
