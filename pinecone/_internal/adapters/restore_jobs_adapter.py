"""Adapter for RestoreJobs API responses."""

from __future__ import annotations

from msgspec import Struct

from pinecone._internal.adapters._decode import convert_response, decode_response
from pinecone._internal.adapters._incompatible import pop_incompatible
from pinecone._internal.incompatible_warning import warn_incompatible
from pinecone.models.backups.list import RestoreJobList
from pinecone.models.backups.model import RestoreJobModel
from pinecone.models.incompatible import IncompatibleRestoreJob
from pinecone.models.vectors.responses import Pagination


class _RestoreJobListEnvelope(Struct, kw_only=True):
    """Internal envelope for the list-restore-jobs response."""

    data: list[RestoreJobModel] = []
    pagination: Pagination | None = None
    incompatible_data: list[IncompatibleRestoreJob] = []


class RestoreJobsAdapter:
    """Transforms raw API JSON into RestoreJobModel / RestoreJobList instances."""

    @staticmethod
    def to_restore_job(data: bytes) -> RestoreJobModel:
        """Decode raw JSON bytes into a RestoreJobModel."""
        return decode_response(data, RestoreJobModel)

    @staticmethod
    def to_restore_job_list(data: bytes) -> RestoreJobList:
        """Decode raw JSON bytes from a list-restore-jobs response into a RestoreJobList."""
        obj = decode_response(data, dict)
        incompatible = pop_incompatible(
            obj,
            "incompatible_data",
            IncompatibleRestoreJob,
            legacy_key="incompatible_restore_jobs",
        )
        envelope = convert_response(obj, _RestoreJobListEnvelope)
        warn_incompatible("restore jobs", incompatible)
        return RestoreJobList(
            envelope.data, pagination=envelope.pagination, incompatible=incompatible
        )
