"""Async Backups namespace: create, list, describe, restore, and delete backups."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from pinecone._internal.adapters.backups_adapter import BackupsAdapter
from pinecone._internal.backups_helpers import (
    RESTORE_TIMEOUT_SECONDS,
    backup_list_params,
    require_index_scope_for_include_deleted,
    restore_request,
)
from pinecone._internal.indexes_helpers import (
    JSON_HEADERS,
    async_poll_index_until_ready,
    validate_wait_timeout,
)
from pinecone._internal.keyword_only import keyword_only_methods
from pinecone._internal.validation import require_non_empty, require_str
from pinecone.models.backups.list import BackupList
from pinecone.models.backups.model import BackupModel

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pinecone._internal.http_client import AsyncHTTPClient
    from pinecone.models.backups.model import CreateIndexFromBackupResponse
    from pinecone.models.enums import DeletionProtection
    from pinecone.models.indexes.index import IndexModel
    from pinecone.models.indexes.read_capacity import ReadCapacityParams

logger = logging.getLogger(__name__)


@keyword_only_methods
class AsyncBackups:
    """Stored, point-in-time snapshots of a serverless or BYOC index.

    A backup captures an index's records and schema so that a new index can
    be created from it later with
    :meth:`~pinecone.async_client.backups.AsyncBackups.restore`. Backups are
    identified by a ``backup_id`` and outlive the index they were taken
    from. Reached as ``pc.backups``; not constructed directly.

    Pod-based indexes cannot be backed up; their snapshot mechanism is
    :class:`~pinecone.async_client.collections.AsyncCollections`.

    Examples:

        .. code-block:: python

            from pinecone import AsyncPinecone

            async with AsyncPinecone(api_key="your-api-key") as pc:
                page = await pc.backups.list(limit=100)
                print([b.backup_id for b in page])

    .. seealso::
       - :meth:`~pinecone.async_client.indexes.AsyncIndexes.list_backups`,
         the index-scoped listing, which walks every page for you.
       - `Error handling <https://sdk.pinecone.io/python/guides/error-handling.html>`__,
         for the exceptions these methods raise and which ones to retry.
    """

    def __init__(self, http: AsyncHTTPClient, host_cache: dict[str, str] | None = None) -> None:
        self._http = http
        self._host_cache: dict[str, str] = host_cache if host_cache is not None else {}
        self._adapter = BackupsAdapter()

    def __repr__(self) -> str:
        """Return developer-friendly representation."""
        return "AsyncBackups()"

    async def create(
        self,
        *,
        index_name: str,
        name: str | None = None,
        description: str | None = None,
    ) -> BackupModel:
        """Create a backup of an existing index.

        Only serverless and BYOC indexes can be backed up. The call returns as
        soon as the server accepts the request, not when the backup is ready.

        Args:
            index_name (str): Name of the index to back up.
            name (str | None): Name for the backup, e.g. ``"daily-20240115"``.
                When omitted, the backup has no name and is identified only
                by its ``backup_id``.
            description (str | None): Description for the backup.

        Returns:
            A :class:`BackupModel` describing the new backup, with ``status``
            ``"Initializing"``. Poll :meth:`describe` to follow it.

        Raises:
            :exc:`PineconeValueError`: If *index_name* is empty.
            :exc:`PineconeTypeError`: If *index_name* is not a ``str``.
            :exc:`ForbiddenError`: If the organization's plan does not
                include backups.
            :exc:`NotFoundError`: If *index_name* does not resolve to an
                index in this project.
            :exc:`ApiError`: If *index_name* names a pod-based index, which
                is snapshotted into a collection rather than a backup.

        Examples:
            Poll :meth:`describe` until the status *leaves*
            ``"Initializing"``. A backup that fails settles on
            ``"InitializationFailed"``, so waiting for ``"Ready"`` alone could
            loop forever.

            .. code-block:: python

                import asyncio

                from pinecone import AsyncPinecone

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    backup = await pc.backups.create(index_name="product-search")
                    print(backup.backup_id, backup.status)

                    while backup.status == "Initializing":
                        await asyncio.sleep(10)
                        backup = await pc.backups.describe(backup_id=backup.backup_id)
                    print(backup.status)

            Give the backup a name and description so a later listing
            identifies it by more than its ``backup_id``:

            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    backup = await pc.backups.create(
                        index_name="product-search",
                        name="daily-20240115",
                        description="Scheduled daily backup before reindexing",
                    )

        .. seealso::
           - :meth:`~pinecone.async_client.backup_schedules.AsyncBackupSchedules.create`,
             for backups on a recurring cadence.
           - :meth:`~pinecone.async_client.backups.AsyncBackups.restore`, to
             restore a backup into a new index.
        """
        require_non_empty("index_name", index_name)
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if description is not None:
            body["description"] = description
        logger.info("Creating backup for index %r", index_name)
        response = await self._http.post(
            f"/indexes/{quote(index_name, safe='')}/backups", json=body
        )
        result = self._adapter.to_backup(response.content)
        logger.debug("Created backup %r", result.backup_id)
        return result

    async def list(
        self,
        *,
        index_name: str | None = None,
        limit: int | None = None,
        pagination_token: str | None = None,
        include_deleted: bool | None = None,
    ) -> BackupList:
        """List one page of backups.

        Backups this API version can't describe are left out and listed in
        the returned page's ``incompatible`` attribute; the first response that
        includes any emits a one-time
        :class:`~pinecone.errors.IncompatibleResourceWarning`.

        When *index_name* is given, lists backups of that index only;
        otherwise lists every backup in the project. One call returns one
        page, and iterating the result does not fetch the next one. Follow
        ``pagination.next`` yourself (see
        `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__),
        or use
        :meth:`~pinecone.async_client.indexes.AsyncIndexes.list_backups`,
        which walks every page of one index's backups for you.

        Args:
            index_name (str | None): Index name to scope the listing to, or
                ``None`` for every backup in the project.
            limit (int | None): Maximum number of results per page, e.g.
                ``100``. When ``None``, the server applies its default. The
                SDK drops *limit* when *pagination_token* is given, because
                the token already carries the page size.
            pagination_token (str | None): Token for the next page, taken
                from ``BackupList.pagination.next``.
            include_deleted (bool | None): When ``True``, include backups of
                every index that has ever used *index_name*, including
                deleted ones. Defaults to the server's behavior, which
                excludes them. Only valid together with *index_name*.

        Returns:
            A :class:`BackupList` holding one page, supporting iteration,
            ``len()``, and index access. ``pagination`` is ``None`` on the
            final page. Backups created or deleted during a walk can shift
            later pages, so de-duplicate by ``backup_id``.

        Raises:
            :exc:`PineconeTypeError`: If *index_name* is given and is not a ``str``.
            :exc:`PineconeValueError`: If *include_deleted* is given without
                *index_name*.
            :exc:`NotFoundError`: If *index_name* does not name an active
                index and *include_deleted* is not ``True``.

        Examples:
            Passing *index_name* scopes the listing to one index:

            .. code-block:: python

                from pinecone import AsyncPinecone

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    for backup in await pc.backups.list(index_name="product-search"):
                        print(backup.name, backup.status)

            Walk every page of the project-wide listing:

            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    page = await pc.backups.list(limit=100)
                    backups = list(page)
                    while page.pagination and page.pagination.next:
                        page = await pc.backups.list(
                            pagination_token=page.pagination.next
                        )
                        backups.extend(page)
                    print([b.backup_id for b in backups])

            Pass ``include_deleted=True`` to reach the backups of an index
            you have already deleted:

            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    orphaned = await pc.backups.list(
                        index_name="legacy-catalog",
                        include_deleted=True,
                    )
                    print([b.backup_id for b in orphaned if b.source_index_deleted_at])

        .. note::
           If every index that used *index_name* has been deleted, listing
           without *include_deleted* raises :exc:`NotFoundError` rather than
           returning an empty list. Pass ``include_deleted=True`` to see
           their backups.

        .. versionchanged:: 10.0
           Added *include_deleted*. :class:`BackupModel` now carries
           :attr:`~pinecone.models.backups.model.BackupModel.source_index_deleted_at`
           instead of ``dimension``/``metric``.
        """
        require_index_scope_for_include_deleted(index_name, include_deleted)
        params: dict[str, Any] = backup_list_params(
            limit=limit,
            pagination_token=pagination_token,
            include_deleted=include_deleted,
        )

        if index_name is not None:
            require_str("index_name", index_name)
            path = f"/indexes/{quote(index_name, safe='')}/backups"
        else:
            path = "/backups"

        logger.info("Listing backups (path=%s)", path)
        response = await self._http.get(path, params=params)
        result = self._adapter.to_backup_list(response.content)
        logger.debug("Listed %d backups", len(result))
        return result

    async def describe(self, *, backup_id: str) -> BackupModel:
        """Get the current state of one backup.

        Args:
            backup_id (str): The identifier of the backup to describe.

        Returns:
            A :class:`BackupModel` whose ``status`` is ``"Initializing"``,
            ``"Ready"``, or ``"InitializationFailed"``, alongside the
            ``source_index_name`` it was taken from, the captured ``schema``,
            and the ``record_count`` and ``size_bytes`` of the snapshot.

        Raises:
            :exc:`PineconeValueError`: If *backup_id* is empty.
            :exc:`PineconeTypeError`: If *backup_id* is not a ``str``.
            :exc:`NotFoundError`: If the backup does not exist.

        Examples:
            .. code-block:: python

                from pinecone import AsyncPinecone

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    backup = await pc.backups.describe(backup_id="bk-abc123")
                    print(backup.status, backup.source_index_name)

        .. seealso::
           :meth:`~pinecone.async_client.indexes.AsyncIndexes.describe_backup`,
           the same call under the ``indexes`` namespace.
        """
        require_non_empty("backup_id", backup_id)
        logger.info("Describing backup %r", backup_id)
        response = await self._http.get(f"/backups/{quote(backup_id, safe='')}")
        result = self._adapter.to_backup(response.content)
        logger.debug("Described backup %r", backup_id)
        return result

    async def get(self, *, backup_id: str) -> BackupModel:
        """Get detailed information about a backup (alias for :meth:`describe`).

        Args:
            backup_id (str): The identifier of the backup.

        Returns:
            A :class:`BackupModel` whose ``status`` is ``"Initializing"``,
            ``"Ready"``, or ``"InitializationFailed"``, alongside the
            ``source_index_name`` it was taken from, the captured ``schema``,
            and the ``record_count`` and ``size_bytes`` of the snapshot.

        Raises:
            :exc:`PineconeValueError`: If *backup_id* is empty.
            :exc:`PineconeTypeError`: If *backup_id* is not a ``str``.
            :exc:`NotFoundError`: If the backup does not exist.

        Examples:
            .. code-block:: python

                from pinecone import AsyncPinecone

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    backup = await pc.backups.get(backup_id="bk-abc123")
                    print(backup.status, backup.source_index_name)
        """
        return await self.describe(backup_id=backup_id)

    async def delete(self, *, backup_id: str) -> None:
        """Delete a backup.

        Args:
            backup_id (str): The identifier of the backup to delete.

        Raises:
            :exc:`PineconeValueError`: If *backup_id* is empty.
            :exc:`PineconeTypeError`: If *backup_id* is not a ``str``.
            :exc:`NotFoundError`: If the backup does not exist.
            :exc:`FailedPreconditionError`: If a restore job from this backup
                is still running. Wait for it to finish, then delete.

        Examples:
            Deleting a backup leaves its source index, other backups of that
            index, and any index restored from it untouched:

            .. code-block:: python

                from pinecone import AsyncPinecone

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    await pc.backups.delete(backup_id="bk-abc123")
        """
        require_non_empty("backup_id", backup_id)
        logger.info("Deleting backup %r", backup_id)
        await self._http.delete(f"/backups/{quote(backup_id, safe='')}")
        logger.debug("Deleted backup %r", backup_id)

    async def restore(
        self,
        *,
        name: str,
        backup_id: str,
        deletion_protection: DeletionProtection | str | None = None,
        tags: Mapping[str, str] | None = None,
        read_capacity: ReadCapacityParams | dict[str, Any] | None = None,
        deployment: dict[str, Any] | None = None,
        timeout: int | None = None,
    ) -> CreateIndexFromBackupResponse | IndexModel:
        """Create a new index by restoring from a backup.

        Polls until the restored index is ready, unless *timeout* is ``-1``. This
        is the only supported way to restore a backup:
        :meth:`~pinecone.async_client.indexes.AsyncIndexes.create` rejects
        ``source_backup_id=`` with a message pointing here.

        Args:
            name (str): Name for the new index.
            backup_id (str): Identifier of the backup to restore from. Obtain it from
                :meth:`AsyncBackups.create
                <pinecone.async_client.backups.AsyncBackups.create>` or
                :meth:`AsyncBackups.list
                <pinecone.async_client.backups.AsyncBackups.list>`.
            deletion_protection (DeletionProtection | str | None): ``"enabled"`` or
                ``"disabled"``. Defaults to ``"disabled"`` server-side when omitted.
            tags (Mapping[str, str] | None): Optional key-value tags for the new index.
                When omitted, the server copies the backup's own tags. Pass
                ``{}`` to restore without any tags.
            read_capacity (ReadCapacityParams | dict[str, Any] | None): Optional
                read capacity for the restored index — ``{"mode": "OnDemand"}`` or
                ``{"mode": "Dedicated", "dedicated": {"node_type": ..., "shards": ...,
                "scaling": "Manual", "manual": {"replicas": ...}}}``, or ``"scaling":
                "Auto"`` with ``"auto": {"min_replicas": ..., "max_replicas": ...}``
                instead of ``manual``. Omitted entirely
                when ``None``, leaving the server's on-demand default in place.
                Serverless backups only; the server rejects a dedicated
                configuration too small to hold the backup.
            deployment (dict[str, Any] | None): Where to create the restored
                index, in the same shape as ``deployment=`` on
                ``indexes.create``: ``{"deployment_type": "managed", "cloud":
                ..., "region": ...}`` or ``{"deployment_type": "byoc",
                "environment": ...}``. Omitted when ``None``, so the server
                restores to the cloud and region, or the BYOC environment, the
                backup was taken in. A managed restore must stay on the
                backup's cloud, and a BYOC restore in the backup's
                environment; the server enforces both.
            timeout (int | None): Seconds to wait for readiness. ``None`` (default)
                blocks up to 300 s. ``-1`` returns a :class:`CreateIndexFromBackupResponse`
                immediately (contains ``restore_job_id`` and ``index_id``) without polling.
                Waiting ends on ``status.ready``, not on read capacity:
                dedicated read capacity can still be provisioning
                (``read_capacity.status.state`` ``"Migrating"`` or
                ``"Scaling"``), and a
                :meth:`~pinecone.async_client.indexes.AsyncIndexes.configure`
                that changes read capacity before it reaches ``"Ready"`` raises
                :exc:`~pinecone.errors.exceptions.ConflictError`.

        Returns:
            A :class:`CreateIndexFromBackupResponse` when *timeout* is ``-1`` (contains
            ``restore_job_id`` and ``index_id``), or an :class:`IndexModel` describing
            the restored index once it is ready.

        Raises:
            :exc:`PineconeValueError`: If *name* or *backup_id* is empty,
                *read_capacity* is an empty dict, *tags* has too many entries or a
                key or value the server does not allow, the request holds NaN or
                infinity, or *timeout* is negative and not ``-1``. Raised before any
                request is sent.
            :exc:`PineconeTypeError`: If *name* or *backup_id* is not a ``str``, or
                *tags* is not a mapping of ``str`` to ``str``.
            :exc:`PineconeTimeoutError`: If the index is not ready within the timeout.
            :exc:`IndexInitFailedError`: If the index enters ``InitializationFailed`` state.
            :exc:`IndexTerminatedError`: If the index enters ``Failed``,
                ``Terminating`` or ``Disabled`` state.
            :exc:`NotFoundError`: If *backup_id* does not match an existing backup.
            :exc:`ConflictError`: If an index named *name* already exists.
            :exc:`ApiError`: If the API returns another error response, for
                example if the backup is not yet complete.

        Examples:

            The default form blocks until the restored index is ready and hands
            back the index itself, so the next call can use it:

            .. code-block:: python

                from pinecone import AsyncPinecone

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    index = await pc.backups.restore(
                        name="product-search-restored",
                        backup_id="bk-abc123",
                    )
                    print(index.status.state)

            ``timeout=-1`` returns as soon as the restore is accepted. What
            comes back is a :class:`CreateIndexFromBackupResponse`, not an
            index — the index does not exist yet, so follow the restore through
            ``pc.restore_jobs`` rather than treating the return value as one:

            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    result = await pc.backups.restore(
                        name="product-search-restored",
                        backup_id="bk-abc123",
                        timeout=-1,
                    )
                    job = await pc.restore_jobs.describe(job_id=result.restore_job_id)
                    print(job.status)

            A restore can land straight onto dedicated read nodes instead of
            the on-demand default:

            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    index = await pc.backups.restore(
                        name="product-search-restored",
                        backup_id="bk-abc123",
                        read_capacity={
                            "mode": "Dedicated",
                            "dedicated": {
                                "node_type": "t1",
                                "shards": 2,
                                "scaling": "Manual",
                                "manual": {"replicas": 2},
                            },
                        },
                    )
                    print(index.status.state)

            Restore into a different region of the backup's cloud:

            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    index = await pc.backups.restore(
                        name="product-search-west",
                        backup_id="bk-abc123",
                        deployment={
                            "deployment_type": "managed",
                            "cloud": "aws",
                            "region": "us-west-2",
                        },
                    )
                    print(index.status.state)

        .. versionadded:: 11.2.0
           Before 11.2.0, use ``pc.create_index_from_backup()``, which takes the same
           arguments and still works.
        """
        from pinecone.async_client.indexes import AsyncIndexes

        validate_wait_timeout(timeout, none_means=f"wait up to {RESTORE_TIMEOUT_SECONDS} seconds")
        request = restore_request(
            name=name,
            backup_id=backup_id,
            deletion_protection=deletion_protection,
            tags=tags,
            read_capacity=read_capacity,
            deployment=deployment,
        )
        logger.info("Restoring backup %r into index %r", backup_id, name)
        response = await self._http.post(
            f"/backups/{quote(backup_id, safe='')}/create-index",
            content=BackupsAdapter.to_create_index_from_backup_request(request),
            headers=JSON_HEADERS,
        )
        started = BackupsAdapter.to_create_index_from_backup_response(response.content)
        if timeout == -1:
            return started

        describe = AsyncIndexes(http=self._http, host_cache=self._host_cache).describe
        wait = RESTORE_TIMEOUT_SECONDS if timeout is None else timeout
        return await async_poll_index_until_ready(describe, name, wait)
