"""Adapter for data plane vector operation responses.

Transforms raw API JSON bytes into typed SDK response models. Each method
handles camelCase -> snake_case mapping via msgspec's ``rename="camel"``
on the target Struct, plus any pre-processing documented in its docstring.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pinecone._internal.adapters._decode import decode_response, decode_response_lax
from pinecone.models.namespaces.models import (
    ListNamespaceAliasesResponse,
    ListNamespacesResponse,
    NamespaceAliasDescription,
    NamespaceDescription,
)
from pinecone.models.response_info import ResponseInfo
from pinecone.models.vectors.responses import (
    DescribeIndexStatsResponse,
    FetchByMetadataResponse,
    FetchResponse,
    ListResponse,
    QueryResponse,
    UpdateResponse,
    UpsertResponse,
)
from pinecone.models.vectors.search import SearchRecordsResponse

if TYPE_CHECKING:
    import httpx


def extract_response_info(response: httpx.Response) -> ResponseInfo:
    """Build a :class:`ResponseInfo` from *response* headers.

    Captures every header on *response*. httpx normalizes all header
    names to lowercase on the wire, so no explicit lowering is needed.
    Typed convenience properties on :class:`ResponseInfo`
    (``request_id``, ``lsn_reconciled``, ``lsn_committed``) read from
    the stored ``raw_headers`` dict.
    """
    return ResponseInfo(
        raw_headers=dict(response.headers),
    )


class VectorsAdapter:
    """Transforms raw API JSON into typed data-plane response models."""

    @staticmethod
    def to_upsert_response(data: bytes) -> UpsertResponse:
        """Decode raw JSON bytes into an UpsertResponse.

        Transformations:
            - Direct decode; camelCase handled by Struct rename.
        """
        return decode_response(data, UpsertResponse)

    @staticmethod
    def to_query_response(data: bytes) -> QueryResponse:
        """Decode raw JSON bytes into a QueryResponse.

        Transformations:
            - Deprecated ``results`` field silently ignored (forbid_unknown_fields
              is False by default; claim unified-rs-0012).
            - Null namespace normalized to empty string via ``__post_init__``
              on QueryResponse (claim unified-rs-0013).
        """
        return decode_response(data, QueryResponse)

    @staticmethod
    def to_fetch_response(data: bytes) -> FetchResponse:
        """Decode raw JSON bytes into a FetchResponse.

        Transformations:
            - Direct decode; camelCase handled by Struct rename.
        """
        return decode_response(data, FetchResponse)

    @staticmethod
    def to_fetch_by_metadata_response(data: bytes) -> FetchByMetadataResponse:
        """Decode raw JSON bytes into a FetchByMetadataResponse.

        Transformations:
            - Direct decode; camelCase handled by Struct rename.
        """
        return decode_response(data, FetchByMetadataResponse)

    @staticmethod
    def to_stats_response(data: bytes) -> DescribeIndexStatsResponse:
        """Decode raw JSON bytes into a DescribeIndexStatsResponse.

        Transformations:
            - Direct decode; camelCase handled by Struct rename.
        """
        return decode_response(data, DescribeIndexStatsResponse)

    @staticmethod
    def to_list_response(data: bytes) -> ListResponse:
        """Decode raw JSON bytes into a ListResponse.

        Transformations:
            - Direct decode; camelCase handled by Struct rename.
        """
        return decode_response(data, ListResponse)

    @staticmethod
    def to_update_response(data: bytes) -> UpdateResponse:
        """Decode raw JSON bytes into an UpdateResponse.

        Transformations:
            - Direct decode; camelCase handled by Struct rename.
        """
        return decode_response(data, UpdateResponse)

    @staticmethod
    def to_search_response(data: bytes) -> SearchRecordsResponse:
        """Decode raw JSON bytes into a SearchRecordsResponse.

        Transformations:
            - Direct decode; search API uses snake_case natively.
        """
        return decode_response(data, SearchRecordsResponse)

    @staticmethod
    def to_namespace_description(data: bytes) -> NamespaceDescription:
        """Decode raw JSON bytes into a NamespaceDescription.

        Transformations:
            - Uses lax decoding (strict=False) because the namespace API returns
              ``record_count`` as a string-encoded integer (e.g. ``"0"``), not an
              int; strict decoding raises ValidationError (claim IT-0010).
        """
        return decode_response_lax(data, NamespaceDescription)

    @staticmethod
    def to_list_namespaces_response(data: bytes) -> ListNamespacesResponse:
        """Decode raw JSON bytes into a ListNamespacesResponse.

        Transformations:
            - Uses lax decoding (strict=False) because the namespace API returns
              ``record_count`` as a string-encoded integer (e.g. ``"0"``), not an
              int; strict decoding raises ValidationError (claim IT-0010).
        """
        return decode_response_lax(data, ListNamespacesResponse)

    @staticmethod
    def to_namespace_alias_description(data: bytes) -> NamespaceAliasDescription:
        """Decode raw JSON bytes into a NamespaceAliasDescription.

        Transformations:
            - Direct decode; the alias API uses snake_case natively.
        """
        return decode_response(data, NamespaceAliasDescription)

    @staticmethod
    def to_list_namespace_aliases_response(data: bytes) -> ListNamespaceAliasesResponse:
        """Decode raw JSON bytes into a ListNamespaceAliasesResponse.

        Transformations:
            - Direct decode; the alias API uses snake_case natively.
        """
        return decode_response(data, ListNamespaceAliasesResponse)

    @staticmethod
    def to_delete_response(data: bytes) -> None:
        """Handle delete response (empty body).

        The delete endpoint returns an empty JSON object ``{}``.
        No model is needed — this method exists for adapter completeness.
        """
