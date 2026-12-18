"""Resources that exist in the project but that this SDK version cannot describe.

A resource created with features a later API version added still counts
toward the project, but this SDK version cannot show it. List responses leave
it out of their items and report only its identifier, the API versions that
can describe it, and a message. Describing or changing it with this SDK
version raises :exc:`~pinecone.errors.FailedPreconditionError` whose
``reason`` is ``RESOURCE_INCOMPATIBLE_WITH_API_VERSION``.

Every class here carries the same three fields after its identifier:

- ``minimum_api_version`` (``str | None``): the earliest generally available
  API version that can describe the resource, such as ``"2027-04"``, in the
  form the ``X-Pinecone-Api-Version`` header uses. Every later generally
  available version can describe it too. ``None`` when no generally available
  version can yet.
  `API versions by SDK release <https://sdk.pinecone.io/python/reference/api-versions.html>`__
  lists the SDK release that sends each API version.
- ``preview_api_version`` (``str | None``): the earliest early-access API
  version that can describe it, such as ``"2027-07.alpha"``, or ``None``. It
  is set independently of ``minimum_api_version``; when both are ``None``, no
  public API version can describe the resource yet.
- ``message`` (``str``): why it can't be described and what to do. The wording
  may change: act on the two version fields, not on this text.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from msgspec import Struct

from pinecone.models._mixin import StructDictMixin

__all__ = [
    "IncompatibleBackup",
    "IncompatibleBackupSchedule",
    "IncompatibleCollection",
    "IncompatibleIndex",
    "IncompatibleResource",
    "IncompatibleRestoreJob",
]


class IncompatibleResource(StructDictMixin, Struct, kw_only=True):
    """What every incompatible-resource entry has in common.

    A list result's ``incompatible`` attribute holds instances of the
    subclasses below; a :class:`~pinecone.models.pagination.Paginator` types
    its ``incompatible`` with this base class. :attr:`resource_id` reads the
    identifier whatever the subclass calls it.
    """

    _id_field: ClassVar[str] = ""

    if TYPE_CHECKING:
        minimum_api_version: str | None
        preview_api_version: str | None
        message: str

    @property
    def resource_id(self) -> str:
        """The resource's identifier: its name, or its ID where it has no name.

        Examples:
            >>> from pinecone import IncompatibleBackup
            >>> IncompatibleBackup(backup_id="bk-2027").resource_id
            'bk-2027'
        """
        return str(getattr(self, self._id_field, ""))


class IncompatibleIndex(IncompatibleResource, kw_only=True):
    """An index this API version cannot describe.

    :meth:`~pinecone.client.indexes.Indexes.list` leaves such an index out
    and lists it in the result's ``incompatible`` attribute;
    :meth:`~pinecone.client.indexes.Indexes.list_incompatible` returns just
    these.
    Describing or configuring it, backing it up, scheduling its backups, or
    creating a collection from it raises
    :exc:`~pinecone.errors.FailedPreconditionError`. Deleting it still works
    unless deletion protection is on, which this API version cannot turn off.

    Attributes:
        name (str): Name of the index.
        minimum_api_version (str | None): Earliest generally available API
            version that can describe the index, or ``None``.
        preview_api_version (str | None): Earliest early-access API version
            that can describe the index, or ``None``.
        message (str): Why the index can't be described and what to do.
    """

    _id_field: ClassVar[str] = "name"

    name: str
    minimum_api_version: str | None = None
    preview_api_version: str | None = None
    message: str = ""


class IncompatibleCollection(IncompatibleResource, kw_only=True):
    """A collection this API version cannot describe.

    :meth:`~pinecone.client.collections.Collections.list` leaves such a
    collection out and lists it in the result's ``incompatible`` attribute;
    :meth:`~pinecone.client.collections.Collections.list_incompatible`
    returns just these. Describing it raises :exc:`~pinecone.errors.FailedPreconditionError`;
    deleting it still works.

    Attributes:
        name (str): Name of the collection.
        minimum_api_version (str | None): Earliest generally available API
            version that can describe the collection, or ``None``.
        preview_api_version (str | None): Earliest early-access API version
            that can describe the collection, or ``None``.
        message (str): Why the collection can't be described and what to do.
    """

    _id_field: ClassVar[str] = "name"

    name: str
    minimum_api_version: str | None = None
    preview_api_version: str | None = None
    message: str = ""


class IncompatibleBackup(IncompatibleResource, kw_only=True):
    """A backup this API version cannot describe.

    Listed in the ``incompatible`` attribute of a
    :class:`~pinecone.models.backups.list.BackupList` or
    :class:`~pinecone.models.backups.list.BackupScheduleHistoryList` page
    instead of its items. Describing it, or creating an index from it, raises
    :exc:`~pinecone.errors.FailedPreconditionError`; deleting it still works.

    Attributes:
        backup_id (str): Identifier of the backup.
        minimum_api_version (str | None): Earliest generally available API
            version that can describe the backup, or ``None``.
        preview_api_version (str | None): Earliest early-access API version
            that can describe the backup, or ``None``.
        message (str): Why the backup can't be described and what to do.
    """

    _id_field: ClassVar[str] = "backup_id"

    backup_id: str
    minimum_api_version: str | None = None
    preview_api_version: str | None = None
    message: str = ""


class IncompatibleRestoreJob(IncompatibleResource, kw_only=True):
    """A restore job this API version cannot describe.

    Listed in the ``incompatible`` attribute of a
    :class:`~pinecone.models.backups.list.RestoreJobList` page instead of its
    items. Describing it raises
    :exc:`~pinecone.errors.FailedPreconditionError`.

    Attributes:
        restore_job_id (str): Identifier of the restore job.
        minimum_api_version (str | None): Earliest generally available API
            version that can describe the restore job, or ``None``.
        preview_api_version (str | None): Earliest early-access API version
            that can describe the restore job, or ``None``.
        message (str): Why the restore job can't be described and what to do.
    """

    _id_field: ClassVar[str] = "restore_job_id"

    restore_job_id: str
    minimum_api_version: str | None = None
    preview_api_version: str | None = None
    message: str = ""


class IncompatibleBackupSchedule(IncompatibleResource, kw_only=True):
    """A backup schedule this API version cannot describe.

    Listed in the ``incompatible`` attribute of a
    :class:`~pinecone.models.backups.list.BackupScheduleList` page instead of
    its items. Describing or updating it raises
    :exc:`~pinecone.errors.FailedPreconditionError`.

    Attributes:
        schedule_id (str): Identifier of the backup schedule.
        minimum_api_version (str | None): Earliest generally available API
            version that can describe the schedule, or ``None``.
        preview_api_version (str | None): Earliest early-access API version
            that can describe the schedule, or ``None``.
        message (str): Why the schedule can't be described and what to do.
    """

    _id_field: ClassVar[str] = "schedule_id"

    schedule_id: str
    minimum_api_version: str | None = None
    preview_api_version: str | None = None
    message: str = ""
