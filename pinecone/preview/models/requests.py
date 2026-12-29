"""Preview index request models (2026-01.alpha API).

These models are the typed boundary for ``PreviewIndexes.create()`` and
``PreviewIndexes.configure()``.  User code passes keyword arguments; the SDK
validates against these models and serialises with msgspec.
"""

from __future__ import annotations

from typing import Any

from msgspec import Struct

__all__ = ["PreviewConfigureIndexRequest", "PreviewCreateIndexRequest"]


class PreviewCreateIndexRequest(Struct, kw_only=True, omit_defaults=True):
    """Request model for creating a preview index.

    .. admonition:: Preview
       :class: warning

       Uses Pinecone API version ``2026-01.alpha``.
       Preview surface is not covered by SemVer — signatures and behavior
       may change in any minor SDK release. Pin your SDK version when
       relying on preview features.

    Attributes:
        schema: Index schema definition (required).
        name: Optional name for the index.
        deployment: Optional deployment configuration.
        read_capacity: Optional read capacity configuration.
        deletion_protection: Optional deletion protection setting.
        tags: Optional key-value tags for the index.
        source_collection: Optional name of an existing collection to create the index from.
        source_backup_id: Optional ID of an existing backup to create the index from.
        cmek_id: Optional Customer-Managed Encryption Key ID (valid for managed/BYOC indexes).
    """

    schema: dict[str, Any]
    name: str | None = None
    deployment: dict[str, Any] | None = None
    read_capacity: dict[str, Any] | None = None
    deletion_protection: str | None = None
    tags: dict[str, str] | None = None
    source_collection: str | None = None
    source_backup_id: str | None = None
    cmek_id: str | None = None


class PreviewConfigureIndexRequest(Struct, kw_only=True, omit_defaults=True):
    """Request model for configuring an existing preview index.

    .. admonition:: Preview
       :class: warning

       Uses Pinecone API version ``2026-01.alpha``.
       Preview surface is not covered by SemVer — signatures and behavior
       may change in any minor SDK release. Pin your SDK version when
       relying on preview features.

    All fields are optional — only provided fields are updated.

    Attributes:
        schema: Optional updated schema definition.
        deployment: Optional updated deployment configuration.
        read_capacity: Optional updated read capacity configuration.
        deletion_protection: Optional updated deletion protection setting.
        tags: Optional updated key-value tags.
    """

    schema: dict[str, Any] | None = None
    deployment: dict[str, Any] | None = None
    read_capacity: dict[str, Any] | None = None
    deletion_protection: str | None = None
    tags: dict[str, str] | None = None
