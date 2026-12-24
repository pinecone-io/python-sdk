"""Shared validation and body-building helpers for sync/async Indexes.

These are pure functions (no I/O) extracted from the duplicated private
methods on ``Indexes`` and ``AsyncIndexes``, plus polling helpers that
encapsulate the describe-until-ready loop.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import time
import warnings
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, TypedDict, cast

from pinecone._internal.validation import require_non_empty, require_str

if TYPE_CHECKING:
    from pinecone.models.indexes.index import IndexModel
from pinecone.errors.exceptions import PineconeValueError, ValidationError
from pinecone.models.enums import DeletionProtection
from pinecone.models.indexes.schema import IndexSchema
from pinecone.models.indexes.specs import ByocSpec, IntegratedSpec

POLL_INTERVAL_SECONDS = 5
JSON_HEADERS = {"Content-Type": "application/json"}

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def _validate_deletion_protection(deletion_protection: DeletionProtection | str) -> None:
    require_str("deletion_protection", resolve_enum_value(deletion_protection))


class IndexKwargs(TypedDict):
    """Typed kwargs for constructing :class:`~pinecone.index.Index` or
    :class:`~pinecone.async_client.async_index.AsyncIndex`.
    """

    host: str
    api_key: str
    additional_headers: dict[str, str]
    timeout: float
    proxy_url: str
    proxy_headers: dict[str, str]
    ssl_ca_certs: str | None
    ssl_verify: bool
    source_tag: str
    connection_pool_maxsize: int


class _LegacyIndexKwargs(IndexKwargs, total=False):
    """IndexKwargs extended with the legacy pool_threads field (sync client only)."""

    pool_threads: int


def resolve_enum_value(value: Any) -> Any:
    """Extract ``.value`` from enum-like objects, pass through otherwise."""
    return value.value if hasattr(value, "value") else value


def lowercase_metric(value: Any) -> Any:
    """Return a similarity metric in the lowercase form the server writes with.

    The server accepts a mixed-case metric such as ``"EUCLIDEAN"`` when an
    index is created but cannot derive a data schema from it, so every write
    to that index then fails. An enum member is resolved to its value first;
    anything that is not a string passes through for the server to judge.
    """
    resolved = resolve_enum_value(value)
    return resolved.lower() if isinstance(resolved, str) else resolved


def lowercase_schema_metrics(fields: Any) -> None:
    """Lowercase, in place, every ``metric`` a ``schema.fields`` mapping declares.

    Covers the dense vector field's own ``metric`` and the ``metric`` inside a
    string field's ``embed`` config. Anything that is not shaped like a field
    is left alone.
    """
    if not isinstance(fields, dict):
        return
    for field in fields.values():
        if not isinstance(field, dict):
            continue
        if "metric" in field:
            field["metric"] = lowercase_metric(field["metric"])
        embed = field.get("embed")
        if isinstance(embed, dict) and "metric" in embed:
            embed["metric"] = lowercase_metric(embed["metric"])


def _legacy_manual_shards_warning(legacy: Any, current: Any) -> str:
    if current is not None:
        outcome = (
            f"read_capacity['dedicated']['shards']={current!r} was also given and wins, "
            f"so manual['shards']={legacy!r} was not sent."
        )
    elif legacy is not None:
        outcome = f"The SDK sent it as read_capacity['dedicated']['shards']={legacy!r}."
    else:
        outcome = "It was None, so no shard count was sent."
    return (
        "read_capacity['dedicated']['manual']['shards'] is deprecated: Pinecone API "
        "version 2026-10 moved the shard count to read_capacity['dedicated']['shards']. "
        f"{outcome} Pass {{'mode': 'Dedicated', 'dedicated': {{'shards': ..., "
        "'scaling': 'Manual', 'manual': {'replicas': ...}}} instead."
    )


def _first_frame_outside_the_sdk() -> int:
    """The ``stacklevel`` naming the caller's frame, for a warning raised by our caller.

    Counted, not fixed: the shards shim runs behind the flat legacy methods and
    the keyword-only wrappers as well as ``Indexes``, and a warning attributed to
    an SDK frame is hidden by Python's default filters.
    """
    frame = sys._getframe(1)
    level = 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame = frame.f_back
        level += 1
    return level


def hoist_legacy_manual_shards(
    read_capacity: Mapping[str, Any] | None, *, patch: bool
) -> dict[str, Any] | None:
    """Send a 2026-07 ``dedicated.manual.shards`` as the 2026-10 ``dedicated.shards``.

    A ``manual`` block without ``scaling`` (and without an ``auto`` block) is
    sent with ``"scaling": "Manual"``: 2026-10 rejects a scaling block sent
    without ``scaling``, and ``manual`` can only mean one value.

    ``dedicated.shards`` wins when both are set, so a block copied from describe
    cannot undo a shard change (Go v8 does the same). A ``manual`` block that
    only carried the shard count is dropped, because 2026-10 rejects a block
    that does not match ``scaling``, and on configure a ``scaling: Manual`` left
    without its block goes with it, because 2026-10 rejects ``scaling`` sent
    alone. A create with ``scaling: Manual`` sends it as ``manual: {}``: create
    requires ``scaling``, its block and ``manual.replicas`` (as 2026-07 did), and
    the spec gives ``replicas`` no default, so the server's error names the
    missing field rather than the SDK choosing a replica count.
    """
    if read_capacity is None:
        return None
    if not isinstance(read_capacity, dict):
        return cast("dict[str, Any]", read_capacity)
    result = dict(read_capacity)
    dedicated = result.get("dedicated")
    if not isinstance(dedicated, dict):
        return result
    manual = dedicated.get("manual")
    if not isinstance(manual, dict):
        return result
    new_dedicated = dict(dedicated)
    result["dedicated"] = new_dedicated
    if "scaling" not in new_dedicated and new_dedicated.get("auto") is None:
        new_dedicated["scaling"] = "Manual"
    if "shards" not in manual:
        return result

    warnings.warn(
        _legacy_manual_shards_warning(manual["shards"], new_dedicated.get("shards")),
        DeprecationWarning,
        stacklevel=_first_frame_outside_the_sdk(),
    )
    remaining = {key: value for key, value in manual.items() if key != "shards"}
    if new_dedicated.get("shards") is None and manual["shards"] is not None:
        new_dedicated["shards"] = manual["shards"]
    if remaining or (not patch and new_dedicated.get("scaling") == "Manual"):
        new_dedicated["manual"] = remaining
    else:
        del new_dedicated["manual"]
        if patch and new_dedicated.get("scaling") == "Manual":
            del new_dedicated["scaling"]
    return result


def validate_byoc_inputs(
    *,
    name: str,
    spec: ByocSpec,
    dimension: int | None,
    deletion_protection: DeletionProtection | str,
) -> None:
    """Client-side validation for BYOC index creation."""
    require_non_empty("name", name)
    if len(name) > 45:
        raise ValidationError("index name must not exceed 45 characters")
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise ValidationError("index name must contain only lowercase letters, digits, and hyphens")
    require_non_empty("environment", spec.environment)
    if dimension is None:
        raise ValidationError("dimension is required for BYOC indexes")

    _validate_deletion_protection(deletion_protection)


def validate_integrated_inputs(
    *,
    name: str,
    spec: IntegratedSpec,
    deletion_protection: DeletionProtection | str = "disabled",
) -> None:
    """Client-side validation for legacy integrated index creation."""
    require_non_empty("name", name)
    if len(name) > 45:
        raise ValidationError("index name must not exceed 45 characters")
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise ValidationError("index name must contain only lowercase letters, digits, and hyphens")
    if not spec.cloud or not spec.cloud.strip():
        raise ValidationError("cloud is required for legacy integrated indexes")
    if not spec.embed.model or not spec.embed.model.strip():
        raise ValidationError("embed model is required for legacy integrated indexes")
    if not spec.embed.field_map:
        raise ValidationError("embed field_map is required for legacy integrated indexes")
    _validate_deletion_protection(deletion_protection)


def build_integrated_body(
    *,
    name: str,
    spec: IntegratedSpec,
    deletion_protection: DeletionProtection | str,
    tags: Mapping[str, str] | None,
    schema: dict[str, Any] | None = None,
    read_capacity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON body for POST /indexes (legacy integrated, model-backed)."""
    embed_body: dict[str, Any] = {
        "model": resolve_enum_value(spec.embed.model),
        "field_map": spec.embed.field_map,
    }
    if spec.embed.dimension is not None:
        embed_body["dimension"] = spec.embed.dimension
    if spec.embed.metric is not None:
        embed_body["metric"] = resolve_enum_value(spec.embed.metric)
    if spec.embed.read_parameters is not None:
        embed_body["read_parameters"] = spec.embed.read_parameters
    if spec.embed.write_parameters is not None:
        embed_body["write_parameters"] = spec.embed.write_parameters

    body: dict[str, Any] = {
        "name": name,
        "cloud": resolve_enum_value(spec.cloud),
        "region": spec.region,
        "embed": embed_body,
    }

    resolved_dp = resolve_enum_value(deletion_protection)
    if resolved_dp != "disabled":
        body["deletion_protection"] = resolved_dp
    if tags is not None:
        body["tags"] = tags
    if schema is not None:
        body["schema"] = _normalize_schema(schema)
    if read_capacity is not None:
        body["read_capacity"] = read_capacity

    return body


def _normalize_schema(raw: dict[str, Any]) -> dict[str, Any]:
    """Wrap a bare fields map in ``{"fields": ...}`` for backend compatibility.

    The backend's ``IndexMetadataMetadataSchema`` requires the top-level
    ``fields`` key. For ergonomic convenience, the SDK accepts either form:

    - ``{"fields": {"genre": {"filterable": True}}}`` (wrapped, per the OpenAPI spec)
    - ``{"genre": {"filterable": True}}`` (bare fields map)

    Both produce the wrapped wire format.
    """
    if list(raw.keys()) == ["fields"] and isinstance(raw.get("fields"), dict):
        return raw
    return {"fields": raw}


def require_semantic_text_keys(index: IndexModel, schema: Any) -> None:
    """Refuse a configure ``semantic_text`` entry keyed by a name the index lacks.

    On a legacy integrated index the API does not reject such a key: it
    renames the semantic_text field, and its field map, to that key, so a
    typo silently stops records from being embedded. Entries of any other
    type, an index with no semantic_text field, and a schema whose fields
    cannot be read are left for the server to judge.
    """
    from pinecone.models.indexes.schema import IndexSchema, SemanticTextField

    semantic_text = sorted(
        name for name, field in index.schema.fields.items() if isinstance(field, SemanticTextField)
    )
    if not semantic_text:
        return
    if isinstance(schema, IndexSchema):
        keys = [name for name, f in schema.fields.items() if isinstance(f, SemanticTextField)]
    elif isinstance(schema, Mapping) and isinstance(schema.get("fields"), Mapping):
        keys = [
            name
            for name, f in schema["fields"].items()
            if isinstance(f, SemanticTextField)
            or (isinstance(f, Mapping) and f.get("type") == "semantic_text")
        ]
    else:
        return
    for key in sorted(k for k in keys if k not in semantic_text):
        if len(semantic_text) == 1:
            named = f"its semantic_text field is {semantic_text[0]!r}"
        else:
            named = f"its semantic_text fields are {', '.join(map(repr, semantic_text))}"
        raise PineconeValueError(
            f"schema field {key!r} isn't a semantic_text field of index {index.name!r}; "
            f"{named}. The API would rename the field to {key!r}, so the index was not changed."
        )


_TERMINAL_STATES = ("Failed", "Terminating", "Disabled")


def validate_wait_timeout(timeout: float | None, *, none_means: str = "wait indefinitely") -> None:
    """Reject a ``timeout`` that is neither ``None``, ``-1`` nor non-negative.

    Raises:
        PineconeValueError: If *timeout* is negative and not ``-1``.
    """
    if timeout is not None and timeout < 0 and timeout != -1:
        raise PineconeValueError(
            f"timeout must be None ({none_means}), -1 (do not wait), or a "
            f"non-negative number of seconds, got {timeout}. Pass -1 to skip waiting."
        )


def poll_sleep_seconds(poll_interval: float, timeout: float | None, start: float) -> float:
    """Return how long to sleep before the next poll without overshooting the deadline."""
    if timeout is None:
        return poll_interval
    remaining = timeout - (time.monotonic() - start)
    return max(0.0, min(poll_interval, remaining))


def poll_index_until_ready(
    describe_fn: Callable[[str], IndexModel],
    name: str,
    timeout: int | None,
    poll_interval: float = 5.0,
) -> IndexModel:
    """Poll ``describe_fn(name)`` until the index is ready or timeout is reached.

    Args:
        describe_fn: Synchronous callable that takes an index name and returns
            an :class:`IndexModel`.
        name: Name of the index to poll.
        timeout: Maximum seconds to wait. ``None`` means wait indefinitely.
        poll_interval: Seconds between successive polls.

    Returns:
        The :class:`IndexModel` once its status is ready. Readiness is
        ``status.ready`` only; ``read_capacity.status.state`` is not
        checked, so dedicated read capacity may still be provisioning.

    Raises:
        IndexInitFailedError: If the index enters ``InitializationFailed`` state.
        IndexTerminatedError: If the index enters ``Failed``, ``Terminating`` or
            ``Disabled`` state while not ready. The server can report a
            ``Disabled`` index as ready, and such an index is returned as is.
        PineconeTimeoutError: If *timeout* seconds elapse without becoming ready.
    """
    from pinecone.errors.exceptions import (
        IndexInitFailedError,
        IndexTerminatedError,
        PineconeTimeoutError,
    )

    start = time.monotonic()
    while True:
        idx = describe_fn(name)
        if idx.status.ready:
            return idx
        if idx.status.state == "InitializationFailed":
            raise IndexInitFailedError(name)
        if idx.status.state in _TERMINAL_STATES:
            raise IndexTerminatedError(name, idx.status.state)
        if timeout is not None:
            elapsed = time.monotonic() - start
            if elapsed >= timeout:
                raise PineconeTimeoutError(f"Index '{name}' not ready after {timeout}s")
        time.sleep(poll_sleep_seconds(poll_interval, timeout, start))


async def async_poll_index_until_ready(
    describe_fn: Callable[[str], Awaitable[IndexModel]],
    name: str,
    timeout: int | None,
    poll_interval: float = 5.0,
) -> IndexModel:
    """Async variant of :func:`poll_index_until_ready`.

    Args:
        describe_fn: Async callable that takes an index name and returns
            an :class:`IndexModel`.
        name: Name of the index to poll.
        timeout: Maximum seconds to wait. ``None`` means wait indefinitely.
        poll_interval: Seconds between successive polls.

    Returns:
        The :class:`IndexModel` once its status is ready. Readiness is
        ``status.ready`` only; ``read_capacity.status.state`` is not
        checked, so dedicated read capacity may still be provisioning.

    Raises:
        IndexInitFailedError: If the index enters ``InitializationFailed`` state.
        IndexTerminatedError: If the index enters ``Failed``, ``Terminating`` or
            ``Disabled`` state while not ready. The server can report a
            ``Disabled`` index as ready, and such an index is returned as is.
        PineconeTimeoutError: If *timeout* seconds elapse without becoming ready.
    """
    from pinecone.errors.exceptions import (
        IndexInitFailedError,
        IndexTerminatedError,
        PineconeTimeoutError,
    )

    start = time.monotonic()
    while True:
        idx = await describe_fn(name)
        if idx.status.ready:
            return idx
        if idx.status.state == "InitializationFailed":
            raise IndexInitFailedError(name)
        if idx.status.state in _TERMINAL_STATES:
            raise IndexTerminatedError(name, idx.status.state)
        if timeout is not None:
            elapsed = time.monotonic() - start
            if elapsed >= timeout:
                raise PineconeTimeoutError(f"Index '{name}' not ready after {timeout}s")
        await asyncio.sleep(poll_sleep_seconds(poll_interval, timeout, start))


_INCOMPATIBLE_REASON = "RESOURCE_INCOMPATIBLE_WITH_API_VERSION"


def pass_host_hint(name: str, exc: Exception) -> Exception:
    """Return *exc*, or for an index this SDK can't describe, the same 412 with
    a message that tells the caller to open the index by host.

    Opening by name looks up the host through describe, which refuses an index
    whose saved settings this SDK can't represent, and its list entry carries no
    host. The data plane still serves the index, so the host from the Pinecone
    console opens it.
    """
    from pinecone.errors.exceptions import FailedPreconditionError

    if not isinstance(exc, FailedPreconditionError) or exc.reason != _INCOMPATIBLE_REASON:
        return exc
    return FailedPreconditionError(
        message=(
            f"{exc.message} This SDK can't read the configuration of index "
            f"{name!r} because settings saved on the index are incompatible with "
            "it. Open the index with pc.index(host=...), using the host shown in "
            "the Pinecone console."
        ),
        status_code=exc.status_code,
        body=exc.body,
        reason=exc.reason,
        headers=exc.headers,
        code=exc.code,
        request_id=exc.request_id,
        details=exc.details,
    )


def require_fields_dict(param: str, schema: dict[str, Any] | IndexSchema) -> None:
    """Require a ``{"fields": {...}}``-shaped schema with at least one field."""
    if isinstance(schema, IndexSchema):
        return
    if not schema:
        raise PineconeValueError(f"{param} cannot be an empty dict")
    fields = schema.get("fields")
    if not isinstance(fields, dict) or "fields" not in schema:
        raise PineconeValueError(
            f"{param} must be a dict of the form {{'fields': {{'<field-name>': "
            "{...}}}} mapping field names to searched-field configurations "
            "(dense_vector, sparse_vector, or string with full_text_search, embed, "
            "or sparse_embed). "
            "Metadata-only fields are not declared at create time in the 2026-07 "
            "API; they are indexed automatically at upsert."
        )
    if not fields:
        raise PineconeValueError(
            f"{param}['fields'] cannot be empty: the 2026-07 API requires at least "
            "one searched field (dense_vector, sparse_vector, or string with "
            "full_text_search, embed, or sparse_embed)."
        )


def require_non_empty_dict(param: str, value: Mapping[str, Any] | None) -> None:
    if value is not None and not value:
        raise PineconeValueError(f"{param} cannot be an empty dict")


def reject_legacy_metadata_schema(schema: dict[str, Any] | IndexSchema) -> None:
    """Raise a guided error for a 9.x metadata ``schema=`` value.

    On 9.x, ``create(schema=...)`` declared filterable metadata fields shaped
    ``{"fields": {"<name>": {"filterable": bool}}}``, with no ``"type"`` key. At
    2026-07 the same keyword declares searched fields instead, so silently
    reinterpreting one as the other would create a wrong index rather than
    fail loudly.
    """
    if not isinstance(schema, dict):
        return
    fields = schema.get("fields")
    if not isinstance(fields, dict) or not fields:
        return
    if all(isinstance(f, dict) and "type" not in f for f in fields.values()):
        raise PineconeValueError(
            f"schema={schema!r} looks like a 9.x metadata schema: none of its fields "
            "carry a 'type' key. At 2026-07, schema= declares searched fields instead "
            "(dense_vector, sparse_vector, or string with full_text_search, embed, or "
            "sparse_embed) — metadata "
            "fields are no longer declared at create time; they are indexed "
            "automatically at upsert. If you meant to declare a searched field, add "
            "'type': 'dense_vector' | 'sparse_vector' | 'string' to each field. See "
            "the migration guide: https://sdk.pinecone.io/python/migration/v10-migration.html"
        )


def embed_to_body(embed: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Normalize dict / EmbedConfig / IndexEmbed into the embed wire dict."""
    if isinstance(embed, Mapping):
        raw: dict[str, Any] = dict(embed)
    else:
        raw = {
            "model": getattr(embed, "model", None),
            "field_map": getattr(embed, "field_map", None),
            "metric": getattr(embed, "metric", None),
            "dimension": getattr(embed, "dimension", None),
            "read_parameters": getattr(embed, "read_parameters", None),
            "write_parameters": getattr(embed, "write_parameters", None),
        }
    model = raw.get("model")
    field_map = raw.get("field_map")
    if not model:
        raise PineconeValueError(
            "embed must include a non-empty 'model' (e.g. 'multilingual-e5-large')"
        )
    if not field_map:
        raise PineconeValueError(
            "embed must include a non-empty 'field_map' "
            "(e.g. {'text': 'chunk_text'}) naming the text field to embed"
        )
    body: dict[str, Any] = {
        "model": resolve_enum_value(model),
        "field_map": dict(field_map),
    }
    optional = ("metric", "dimension", "read_parameters", "write_parameters")
    for key in optional:
        value = raw.get(key)
        if value is not None:
            body[key] = resolve_enum_value(value) if key == "metric" else value
    for key, value in raw.items():
        if key not in body and key not in optional:
            body[key] = value
    return body
