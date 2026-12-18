"""Wrappers for the backup, restore-job, and backup-schedule listing responses."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from pinecone.models._display import IncompatibleDisplay
from pinecone.models.backups.model import BackupModel, RestoreJobModel
from pinecone.models.backups.schedules import BackupScheduleHistoryItem, BackupScheduleModel
from pinecone.models.incompatible import (
    IncompatibleBackup,
    IncompatibleBackupSchedule,
    IncompatibleRestoreJob,
)

if TYPE_CHECKING:
    from pinecone.models.vectors.responses import Pagination


class BackupList(IncompatibleDisplay):
    """One page of backups, plus the token for the next page.

    Returned by :meth:`~pinecone.client.backups.Backups.list`; not constructed
    directly. Iteration, ``len()`` and index access all read the page in hand
    only; :meth:`~pinecone.client.indexes.Indexes.list_backups` is the shape
    that walks every page for you.

    Backups this API version cannot describe are left out of the items and
    listed in :attr:`incompatible`. They count toward the page size, so a
    page can hold fewer backups than ``limit``, or none, while
    :attr:`pagination` still points to more.
    """

    def __init__(
        self,
        backups: list[BackupModel],
        *,
        pagination: Pagination | None = None,
        incompatible: list[IncompatibleBackup] | None = None,
    ) -> None:
        """Initialize a BackupList.

        Args:
            backups: List of :class:`BackupModel` instances representing
                index backups.
            pagination: Optional :class:`Pagination` token for fetching
                additional pages of results.
            incompatible: Backups on this page that this API version
                cannot describe.
        """
        self._backups = backups
        self.pagination = pagination
        self._incompatible = incompatible if incompatible is not None else []

    @property
    def data(self) -> list[BackupModel]:
        """Return the list of backups."""
        return self._backups

    @property
    def incompatible(self) -> list[IncompatibleBackup]:
        """Backups on this page that this API version cannot describe.

        Each one names the API versions that can. Empty when every backup on
        the page can be described.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> page = pc.backups.list(index_name="product-search")
            >>> [(b.backup_id, b.minimum_api_version) for b in page.incompatible]
            [('bk-2027', '2027-04')]
        """
        return self._incompatible

    def __getattr__(self, name: str) -> object:
        """Raise AttributeError for unknown attributes (legacy dict-style delegation)."""
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __iter__(self) -> Iterator[BackupModel]:
        return iter(self._backups)

    def __len__(self) -> int:
        return len(self._backups)

    def __getitem__(self, index: int) -> BackupModel:
        return self._backups[index]

    def to_dict(self) -> dict[str, Any]:
        """Return the list as a serializable dict.

        Returns:
            dict[str, Any]: A dict with a ``"data"`` key containing a list of
            backup dicts, each produced by :meth:`BackupModel.to_dict`. When the
            wrapper has a pagination token, the dict also includes a
            ``"pagination"`` key with the token for fetching the next page,
            and when :attr:`incompatible` is not empty, an ``"incompatible"``
            key with one dict per entry.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> backups = pc.backups.list(index_name="product-search")
            >>> [b["backup_id"] for b in backups.to_dict()["data"]]
            ['bk-abc123']
            >>> "pagination" in backups.to_dict()
            False
        """
        result: dict[str, Any] = {"data": [b.to_dict() for b in self._backups]}
        if self.pagination is not None:
            result["pagination"] = self.pagination.to_dict()
        if self._incompatible:
            result["incompatible"] = [b.to_dict() for b in self._incompatible]
        return result

    def names(self) -> list[str]:
        """Return a list of backup names, falling back to backup_id.

        If a backup has no ``name`` set, its ``backup_id`` is used instead.

        Returns:
            list[str]: Backup names (or IDs when names are absent).

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> backups = pc.backups.list(index_name="product-search")
            >>> backups.names()
            ['daily-20240115']
        """
        return [b.name or b.backup_id for b in self._backups]

    def _items_repr(self) -> str:
        summaries = ", ".join(
            f"<name={(b.name or b.backup_id)!r}, status={b.status!r}, "
            f"source={b.source_index_name!r}>"
            for b in self._backups
        )
        return f"[{summaries}]"


class RestoreJobList(IncompatibleDisplay):
    """One page of restore jobs, plus the token for the next page.

    Returned by :meth:`~pinecone.client.restore_jobs.RestoreJobs.list`; not
    constructed directly. Iteration, ``len()`` and index access all read the
    page in hand only, and the listing itself is best-effort; see that
    method's warning before treating it as an inventory.

    Restore jobs this API version cannot describe are left out of the items
    and listed in :attr:`incompatible`. They count toward the page size,
    so a page can hold fewer jobs than ``limit``, or none, while
    :attr:`pagination` still points to more.
    """

    def __init__(
        self,
        restore_jobs: list[RestoreJobModel],
        *,
        pagination: Pagination | None = None,
        incompatible: list[IncompatibleRestoreJob] | None = None,
    ) -> None:
        """Initialize a RestoreJobList.

        Args:
            restore_jobs: List of :class:`RestoreJobModel` instances
                representing restore operations.
            pagination: Optional :class:`Pagination` token for fetching
                additional pages of results.
            incompatible: Restore jobs on this page that this API
                version cannot describe.
        """
        self._restore_jobs = restore_jobs
        self.pagination = pagination
        self._incompatible = incompatible if incompatible is not None else []

    @property
    def data(self) -> list[RestoreJobModel]:
        """Return the list of restore jobs."""
        return self._restore_jobs

    @property
    def incompatible(self) -> list[IncompatibleRestoreJob]:
        """Restore jobs on this page that this API version cannot describe.

        Each one names the API versions that can. Empty when every job on the
        page can be described.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> page = pc.restore_jobs.list()
            >>> [job.restore_job_id for job in page.incompatible]
            ['rj-2027']
        """
        return self._incompatible

    def __getattr__(self, name: str) -> object:
        """Raise AttributeError for unknown attributes (legacy dict-style delegation)."""
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __iter__(self) -> Iterator[RestoreJobModel]:
        return iter(self._restore_jobs)

    def __len__(self) -> int:
        return len(self._restore_jobs)

    def __getitem__(self, index: int) -> RestoreJobModel:
        return self._restore_jobs[index]

    def to_dict(self) -> dict[str, Any]:
        """Return the list as a serializable dict.

        Returns:
            dict[str, Any]: A dict with a ``"data"`` key containing a list of
            restore job dicts, each produced by :meth:`RestoreJobModel.to_dict`.
            When the wrapper has a pagination token, the dict also includes a
            ``"pagination"`` key with the token for fetching the next page,
            and when :attr:`incompatible` is not empty, an ``"incompatible"``
            key with one dict per entry.

        Examples:
            .. code-block:: python

                from pinecone import Pinecone

                pc = Pinecone(api_key="your-api-key")
                jobs = pc.restore_jobs.list()
                print([r["restore_job_id"] for r in jobs.to_dict()["data"]])
        """
        result: dict[str, Any] = {"data": [r.to_dict() for r in self._restore_jobs]}
        if self.pagination is not None:
            result["pagination"] = self.pagination.to_dict()
        if self._incompatible:
            result["incompatible"] = [r.to_dict() for r in self._incompatible]
        return result

    def _items_repr(self) -> str:
        summaries = ", ".join(
            f"<id={r.restore_job_id!r}, status={r.status!r}, target={r.target_index_name!r}>"
            for r in self._restore_jobs
        )
        return f"[{summaries}]"


class BackupScheduleList(IncompatibleDisplay):
    """One page of an index's backup schedules, plus its next-page token.

    Returned by
    :meth:`~pinecone.client.backup_schedules.BackupSchedules.list`; not
    constructed directly. Iteration, ``len()``, :meth:`names` and
    :meth:`enabled_schedules` all read the page in hand only;
    :meth:`~pinecone.client.backup_schedules.BackupSchedules.iter_schedules`
    walks every page instead.

    Schedules this API version cannot describe are left out of the items and
    listed in :attr:`incompatible`. They count toward the page size, so a
    page can hold fewer schedules than ``limit``, or none, while
    :attr:`pagination` still points to more.
    """

    def __init__(
        self,
        schedules: list[BackupScheduleModel],
        *,
        pagination: Pagination | None = None,
        incompatible: list[IncompatibleBackupSchedule] | None = None,
    ) -> None:
        """Initialize a BackupScheduleList.

        Args:
            schedules: List of :class:`BackupScheduleModel` instances
                representing the backup schedules on an index.
            pagination: Optional :class:`Pagination` token for fetching
                additional pages of results.
            incompatible: Schedules on this page that this API version
                cannot describe.
        """
        self._schedules = schedules
        self.pagination = pagination
        self._incompatible = incompatible if incompatible is not None else []

    @property
    def data(self) -> list[BackupScheduleModel]:
        """Return the list of backup schedules."""
        return self._schedules

    @property
    def incompatible(self) -> list[IncompatibleBackupSchedule]:
        """Schedules on this page that this API version cannot describe.

        Each one names the API versions that can. Empty when every schedule on
        the page can be described.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> page = pc.backup_schedules.list(index_name="product-search")
            >>> [(s.schedule_id, s.minimum_api_version) for s in page.incompatible]
            [('sched-2027', '2027-04')]
        """
        return self._incompatible

    def __getattr__(self, name: str) -> object:
        """Raise AttributeError for attributes this wrapper does not define."""
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __iter__(self) -> Iterator[BackupScheduleModel]:
        return iter(self._schedules)

    def __len__(self) -> int:
        return len(self._schedules)

    def __getitem__(self, index: int) -> BackupScheduleModel:
        return self._schedules[index]

    def to_dict(self) -> dict[str, Any]:
        """Return the list as a serializable dict.

        Returns:
            dict[str, Any]: A dict with a ``"data"`` key containing a list
            of schedule dicts, each produced by
            :meth:`BackupScheduleModel.to_dict`. When the wrapper has a
            pagination token, the dict also includes a ``"pagination"``
            key with the token for fetching the next page, and when
            :attr:`incompatible` is not empty, an ``"incompatible"`` key
            with one dict per entry.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> schedules = pc.backup_schedules.list(index_name="product-search")
            >>> schedules.to_dict()["data"][0]["frequency"]
            'daily'
        """
        result: dict[str, Any] = {"data": [s.to_dict() for s in self._schedules]}
        if self.pagination is not None:
            result["pagination"] = self.pagination.to_dict()
        if self._incompatible:
            result["incompatible"] = [s.to_dict() for s in self._incompatible]
        return result

    def names(self) -> list[str]:
        """Return the schedule names.

        Returns:
            list[str]: Schedule names, in the order the API returned them.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> pc.backup_schedules.list(index_name="product-search").names()
            ['compliance-snapshots']
        """
        return [s.name for s in self._schedules]

    def enabled_schedules(self) -> list[BackupScheduleModel]:
        """Return only the enabled schedules on this page.

        At most one schedule per index can be enabled, so this answers "which
        schedule is running", as long as the listing fits one page.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> schedules = pc.backup_schedules.list(index_name="product-search")
            >>> [s.name for s in schedules.enabled_schedules()]
            ['compliance-snapshots']
        """
        return [s for s in self._schedules if s.enabled]

    def _items_repr(self) -> str:
        summaries = ", ".join(
            f"<name={s.name!r}, frequency={s.frequency!r}, enabled={s.enabled!r}>"
            for s in self._schedules
        )
        return f"[{summaries}]"


class BackupScheduleHistoryList(IncompatibleDisplay):
    """One page of the backups a schedule has produced, plus its next-page token.

    Returned by
    :meth:`~pinecone.client.backup_schedules.BackupSchedules.history`; not
    constructed directly. Iteration, ``len()`` and :meth:`scheduled` all read
    the page in hand only;
    :meth:`~pinecone.client.backup_schedules.BackupSchedules.iter_history`
    walks every page instead.

    Backups this API version cannot describe are left out of the items and
    listed in :attr:`incompatible`. They count toward the page size, so a
    page can hold fewer rows than ``limit``, or none, while :attr:`pagination`
    still points to more.
    """

    def __init__(
        self,
        items: list[BackupScheduleHistoryItem],
        *,
        pagination: Pagination | None = None,
        incompatible: list[IncompatibleBackup] | None = None,
    ) -> None:
        """Initialize a BackupScheduleHistoryList.

        Args:
            items: List of :class:`BackupScheduleHistoryItem` instances
                representing backups produced by one schedule.
            pagination: Optional :class:`Pagination` token for fetching
                additional pages of results.
            incompatible: Backups on this page that this API version
                cannot describe.
        """
        self._items = items
        self.pagination = pagination
        self._incompatible = incompatible if incompatible is not None else []

    @property
    def data(self) -> list[BackupScheduleHistoryItem]:
        """Return the list of history rows."""
        return self._items

    @property
    def incompatible(self) -> list[IncompatibleBackup]:
        """Backups on this page that this API version cannot describe.

        Each one names the API versions that can. Empty when every backup on
        the page can be described.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> runs = pc.backup_schedules.history(
            ...     schedule_id="e88f7273-42aa-47e9-af73-593827136867"
            ... )
            >>> [b.backup_id for b in runs.incompatible]
            ['bk-2027']
        """
        return self._incompatible

    def __getattr__(self, name: str) -> object:
        """Raise AttributeError for attributes this wrapper does not define."""
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __iter__(self) -> Iterator[BackupScheduleHistoryItem]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> BackupScheduleHistoryItem:
        return self._items[index]

    def to_dict(self) -> dict[str, Any]:
        """Return the list as a serializable dict.

        Returns:
            dict[str, Any]: A dict with a ``"data"`` key containing a list
            of history-row dicts, each produced by
            :meth:`BackupScheduleHistoryItem.to_dict`. When the wrapper has
            a pagination token, the dict also includes a ``"pagination"``
            key with the token for fetching the next page, and when
            :attr:`incompatible` is not empty, an ``"incompatible"`` key
            with one dict per entry.

        Examples:
            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> runs = pc.backup_schedules.history(
            ...     schedule_id="e88f7273-42aa-47e9-af73-593827136867"
            ... )
            >>> runs.to_dict()["data"][0]["name"]
            'compliance-snapshots-20260403T060000Z'
        """
        result: dict[str, Any] = {"data": [item.to_dict() for item in self._items]}
        if self.pagination is not None:
            result["pagination"] = self.pagination.to_dict()
        if self._incompatible:
            result["incompatible"] = [b.to_dict() for b in self._incompatible]
        return result

    def scheduled(self) -> list[BackupScheduleHistoryItem]:
        """Return the rows on this page whose status is ``"Scheduled"``.

        The server reports a planned run that has not started as
        ``"Initializing"``, the same status as a run in progress, so this
        returns an empty list. To find finished backups, filter on
        ``status == "Ready"``.
        """
        return [item for item in self._items if item.is_scheduled]

    def _items_repr(self) -> str:
        summaries = ", ".join(
            f"<backup_id={item.backup_id!r}, status={item.status!r}, name={item.name!r}>"
            for item in self._items
        )
        return f"[{summaries}]"
