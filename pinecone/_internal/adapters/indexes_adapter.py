"""Adapter for Indexes API responses (2026-07)."""

from __future__ import annotations

import logging
from typing import Any

import msgspec

from pinecone._internal.adapters._decode import convert_response, decode_response
from pinecone._internal.adapters._incompatible import pop_incompatible
from pinecone._internal.http_client import _encode_json
from pinecone._internal.incompatible_warning import warn_incompatible
from pinecone._internal.indexes_helpers import lowercase_schema_metrics
from pinecone._internal.json_codec import JSONDecodeError, loads
from pinecone.errors.exceptions import ResponseParsingError
from pinecone.models.incompatible import IncompatibleIndex
from pinecone.models.indexes.index import IndexModel
from pinecone.models.indexes.list import IndexList
from pinecone.models.indexes.requests import ConfigureIndexRequest, CreateIndexRequest
from pinecone.models.indexes.schema import (
    IndexSchema,
    _encode_schema_for_request,
    _tag_untyped_schema_fields,
)

_logger = logging.getLogger(__name__)


class _IndexListEnvelope(msgspec.Struct, kw_only=True):
    """Internal envelope for the list-indexes response."""

    indexes: list[IndexModel] = []
    incompatible_indexes: Any = None


class _RawIndexListEnvelope(msgspec.Struct, kw_only=True):
    """Envelope capturing each index as raw JSON so the outer parse always
    succeeds even when individual items fail to decode."""

    indexes: list[msgspec.Raw] = []
    incompatible_indexes: Any = None


def _incompatible_indexes(raw: Any) -> list[IncompatibleIndex]:
    return pop_incompatible(
        {"incompatible_indexes": raw}, "incompatible_indexes", IncompatibleIndex
    )


_DENSE_KEYS = ("dimension", "metric", "embed")


def _skipped_dense_field(obj: Any, model: IndexModel) -> str | None:
    """Name a schema field the decode skipped that may be a dense vector, if any.

    A skipped ``_values`` field, or one carrying a dense vector's keys, could
    be the index's dense vector, so the deprecated vector accessors must not
    resolve from the fields that remain.
    """
    schema = obj.get("schema") if isinstance(obj, dict) else None
    fields = schema.get("fields") if isinstance(schema, dict) else None
    if not isinstance(fields, dict):
        return None
    for name, field in fields.items():
        if name in model.schema.fields:
            continue
        if name == "_values" or (
            isinstance(field, dict) and any(key in field for key in _DENSE_KEYS)
        ):
            return str(name)
    return None


def _drop_none(obj: Any) -> Any:
    """Recursively drop None values from dicts so unset optionals stay off the wire."""
    if isinstance(obj, dict):
        return {k: _drop_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_drop_none(item) for item in obj]
    return obj


def _encode_index_request(
    request: CreateIndexRequest | ConfigureIndexRequest,
    schema: dict[str, Any] | IndexSchema | None,
) -> bytes:
    """Encode a create/configure request body, applying the typed-schema wire rules."""
    body: dict[str, Any] = msgspec.to_builtins(request)
    if isinstance(schema, IndexSchema):
        body["schema"] = _encode_schema_for_request(schema)
    schema_body = body.get("schema")
    if isinstance(schema_body, dict):
        lowercase_schema_metrics(schema_body.get("fields"))
    return _encode_json(_drop_none(body))


class IndexesAdapter:
    """Transforms raw API JSON into IndexModel / IndexList instances."""

    @staticmethod
    def to_create_request(request: CreateIndexRequest) -> bytes:
        """Encode a CreateIndexRequest as JSON bytes with no null-valued keys."""
        return _encode_index_request(request, request.schema)

    @staticmethod
    def to_configure_request(request: ConfigureIndexRequest) -> bytes:
        """Encode a ConfigureIndexRequest as sparse JSON bytes with no null-valued keys."""
        return _encode_index_request(request, request.schema)

    @staticmethod
    def to_index_model(data: bytes) -> IndexModel:
        """Decode raw JSON bytes into an IndexModel.

        A schema field of a type this SDK does not know is skipped, and a
        ``deployment`` or ``read_capacity`` naming an unknown
        ``deployment_type`` or ``mode`` reads as ``None``, so a newer server's
        index still describes. Untyped legacy metadata fields decode as
        :class:`LegacyMetadataField`.
        """
        try:
            return msgspec.json.decode(data, type=IndexModel)
        except (msgspec.ValidationError, msgspec.DecodeError):
            pass
        try:
            obj = loads(data)
        except JSONDecodeError:
            return decode_response(data, IndexModel)
        model = convert_response(_tag_untyped_schema_fields(obj), IndexModel)
        skipped = _skipped_dense_field(obj, model)
        if skipped is not None:
            model._mark_skipped_dense_field(skipped)
        return model

    @staticmethod
    def to_index_list(data: bytes) -> IndexList:
        """Decode raw JSON bytes from a list-indexes response into an IndexList.

        Falls back to parsing each index independently, which tolerates
        unknown variants the same way describe does. An index that still
        cannot be decoded is skipped with a warning naming it, so it does
        not fail the entire list call. Indexes this API version cannot
        describe go to ``incompatible``, with a one-time
        :class:`~pinecone.errors.IncompatibleResourceWarning`.
        """
        result = IndexesAdapter._decode_index_list(data)
        warn_incompatible("indexes", result.incompatible)
        return result

    @staticmethod
    def _decode_index_list(data: bytes) -> IndexList:
        try:
            envelope = msgspec.json.decode(data, type=_IndexListEnvelope)
            return IndexList(
                envelope.indexes, incompatible=_incompatible_indexes(envelope.incompatible_indexes)
            )
        except (msgspec.ValidationError, msgspec.DecodeError):
            pass

        raw_envelope = decode_response(data, _RawIndexListEnvelope)
        result: list[IndexModel] = []
        for raw in raw_envelope.indexes:
            raw_bytes = bytes(raw)
            try:
                result.append(IndexesAdapter.to_index_model(raw_bytes))
            except ResponseParsingError as exc:
                try:
                    name: str = msgspec.json.decode(raw_bytes, type=dict).get("name", "<unknown>")
                except Exception:
                    name = "<unknown>"
                _logger.warning(
                    "Skipping index %r: cannot parse response (%s). "
                    "This usually means the index was created with an older or "
                    "experimental API that uses a field type not recognised by "
                    "this SDK version.",
                    name,
                    exc,
                )
        return IndexList(
            result, incompatible=_incompatible_indexes(raw_envelope.incompatible_indexes)
        )

    @staticmethod
    def to_incompatible_index_list(data: bytes) -> list[IncompatibleIndex]:
        """Decode the ``incompatible_indexes`` of a list-indexes response, without warning.

        Raises:
            ResponseParsingError: If the response is not a JSON object.
        """
        obj = decode_response(data, dict)
        return pop_incompatible(obj, "incompatible_indexes", IncompatibleIndex)
