"""Collections namespace: create, list, describe, and delete operations."""

from __future__ import annotations

import builtins
import logging
from typing import TYPE_CHECKING
from urllib.parse import quote

from pinecone._internal.adapters.collections_adapter import CollectionsAdapter
from pinecone._internal.keyword_only import keyword_only_methods
from pinecone._internal.validation import require_non_empty, require_valid_resource_name
from pinecone.models.collections.list import CollectionList
from pinecone.models.collections.model import CollectionModel
from pinecone.models.incompatible import IncompatibleCollection

if TYPE_CHECKING:
    from pinecone._internal.http_client import HTTPClient

logger = logging.getLogger(__name__)


@keyword_only_methods
class Collections:
    """Control-plane operations for Pinecone collections.

    A collection is a static, point-in-time copy of a pod-based index's vector data,
    held outside the index. Reach it as ``pc.collections``; not constructed directly:
    :class:`~pinecone.Pinecone` builds and caches its own instance on first access.

    Collections are the snapshot mechanism for pod-based indexes;
    :class:`~pinecone.client.backups.Backups` is the one for serverless and BYOC
    indexes. The difference that decides which you want is restore: a backup can be
    restored into a new index with
    :meth:`~pinecone.Pinecone.create_index_from_backup`. This SDK cannot restore a
    collection: only a 9.x release (``pinecone<10``) creates an index from one.

    Examples:
        >>> for col in pc.collections.list():
        ...     print(col.name, col.status)
        movie-embeddings-snapshot Ready
        product-catalog-snapshot Initializing

    .. seealso::
       :class:`~pinecone.client.backups.Backups`, the equivalent for serverless and
       BYOC indexes, and the only snapshot this SDK can restore.
    """

    def __init__(self, http: HTTPClient) -> None:
        self._http = http
        self._adapter = CollectionsAdapter()

    def __repr__(self) -> str:
        """Return developer-friendly representation."""
        return "Collections()"

    def create(self, *, name: str, source: str) -> CollectionModel:
        """Create a collection from an existing pod-based index.

        A collection is a static copy of an index's vector data, held outside
        the index as a snapshot of its contents at the moment it was taken.
        Only a pod-based index can be used as a source, and it must already
        be ready. The call returns as soon as creation starts; it does not
        wait for the collection to become ready.

        Args:
            name (str): Name for the new collection: lowercase
                alphanumeric characters and hyphens, not starting or ending
                with a hyphen (e.g. ``"movie-embeddings-snapshot"``).
            source (str): Name of the pod-based index to copy.

        Returns:
            :class:`~pinecone.models.collections.model.CollectionModel` whose
            ``status`` is ``"Initializing"`` until the snapshot has been built.

        Raises:
            PineconeValueError: If *name* or *source* is empty, or *name*
                doesn't meet the naming rules above.
            PineconeTypeError: If *source* is not a ``str``.
            NotFoundError: If *source* does not name an index in this
                project.

        Examples:
            The collection is still being built when the call returns, so its
            status is ``"Initializing"`` rather than ``"Ready"``:

            >>> col = pc.collections.create(
            ...     name="movie-embeddings-snapshot", source="movie-recommendations"
            ... )
            >>> col.status
            'Initializing'

            There is no ``timeout=`` argument to wait on. Poll
            :meth:`describe` until the status leaves ``"Initializing"``, then
            read ``col.status`` to see where it settled:

            >>> import time
            >>> while col.status == "Initializing":
            ...     time.sleep(5)
            ...     col = pc.collections.describe(col.name)
            >>> col.status
            'Ready'

        .. note::
           This SDK cannot create an index from a collection; only a 9.x release
           (``pinecone<10``) can.
           :meth:`Indexes.create() <pinecone.client.indexes.Indexes.create>` rejects
           ``source_collection``
           with a :exc:`PineconeTypeError` in both spellings: as a top-level keyword
           argument, and nested in a
           :class:`~pinecone.models.indexes.specs.PodSpec` passed to the
           deprecated ``spec=`` argument. If you need a snapshot you can
           restore, back up a serverless index with
           :meth:`Backups.create() <pinecone.client.backups.Backups.create>` and restore it with
           :meth:`~pinecone.Pinecone.create_index_from_backup`.

        .. seealso::
           :meth:`Backups.create() <pinecone.client.backups.Backups.create>`, the serverless
           equivalent,
           whose snapshot can be restored into a new index.
        """
        require_valid_resource_name("name", name)
        require_non_empty("source", source)
        logger.info("Creating collection %r from source %r", name, source)
        response = self._http.post("/collections", json={"name": name, "source": source})
        result = self._adapter.to_collection(response.content)
        logger.debug("Created collection %r", name)
        return result

    def list(self) -> CollectionList:
        """List every collection in the project.

        Collections this API version can't describe are left out and listed in
        the returned list's ``incompatible`` attribute; the first response that
        includes any emits a one-time
        :class:`~pinecone.errors.IncompatibleResourceWarning`.

        There's no filtering, sorting, or pagination; all collections come
        back at once.

        Returns:
            :class:`~pinecone.models.collections.list.CollectionList`, which supports
            iteration, ``len()``, index access, and a ``names()`` convenience method.

        Examples:
            >>> collections = pc.collections.list()
            >>> collections.names()
            ['movie-embeddings-snapshot', 'product-catalog-snapshot']
            >>> for col in collections:
            ...     print(col.name, col.status)
            movie-embeddings-snapshot Ready
            product-catalog-snapshot Initializing

        .. seealso::
           :meth:`Backups.list() <pinecone.client.backups.Backups.list>`
           lists snapshots of
           serverless
           and BYOC indexes, and unlike this one is paginated.
        """
        logger.info("Listing collections")
        response = self._http.get("/collections")
        result = self._adapter.to_collection_list(response.content)
        logger.debug("Listed %d collections", len(result))
        return result

    def list_incompatible(self) -> builtins.list[IncompatibleCollection]:
        """List the collections this API version can't describe.

        :meth:`list` leaves such a collection out, because it uses features a
        newer API version added, and collects it on its result's
        ``incompatible`` attribute with a one-time warning. This method fetches
        only these, and does not warn, since the caller is asking for them.

        Such a collection still exists and counts toward project limits.
        Describing it raises :exc:`~pinecone.errors.FailedPreconditionError`;
        deleting it still works.

        Returns:
            list[:class:`~pinecone.models.incompatible.IncompatibleCollection`]:
            Each entry names the collection and the earliest generally
            available and early-access API versions that can describe it, when
            there are any. Empty when every collection can be described.

        Examples:
            >>> for entry in pc.collections.list_incompatible():
            ...     print(entry.name, entry.minimum_api_version)
            archive-2025 2027-04
        """
        logger.info("Listing incompatible collections")
        response = self._http.get("/collections")
        return self._adapter.to_incompatible_collection_list(response.content)

    def describe(self, name: str) -> CollectionModel:
        """Get details about a collection.

        Args:
            name (str): Name of the collection to describe.

        Returns:
            :class:`~pinecone.models.collections.model.CollectionModel` with ``name``,
            ``status``, ``environment``, ``size`` (bytes on disk), ``dimension``, and
            ``vector_count``.

        Raises:
            PineconeValueError: If *name* is empty.
            PineconeTypeError: If *name* is not a ``str``.
            NotFoundError: If the collection does not exist.

        Examples:
            ``size`` is how much space the snapshot occupies, in bytes, not
            the dimension of its vectors. It, ``dimension``, and
            ``vector_count`` are ``None`` until the collection finishes
            initializing:

            >>> desc = pc.collections.describe("movie-embeddings-snapshot")
            >>> print(desc.status, desc.dimension, desc.vector_count, desc.size)
            Ready 1024 99 3126700

        .. seealso::
           :meth:`Backups.describe() <pinecone.client.backups.Backups.describe>`, the serverless
           equivalent, which reports ``record_count`` and ``size_bytes`` instead.
        """
        require_non_empty("name", name)
        logger.info("Describing collection %r", name)
        response = self._http.get(f"/collections/{quote(name, safe='')}")
        result = self._adapter.to_collection(response.content)
        logger.debug("Described collection %r", name)
        return result

    def delete(self, name: str) -> None:
        """Delete a collection permanently.

        Deletion is asynchronous: the call returns as soon as the request is
        accepted, and the collection can still show up in :meth:`list` for a
        short time afterwards. While a collection is still being created or
        deleted, the server refuses to delete its source index.

        Args:
            name (str): Name of the collection to delete.

        Raises:
            PineconeValueError: If *name* is empty.
            PineconeTypeError: If *name* is not a ``str``.
            NotFoundError: If the collection does not exist.

        Examples:
            >>> pc.collections.delete("movie-embeddings-snapshot")

        .. seealso::
           :meth:`Backups.delete() <pinecone.client.backups.Backups.delete>`, the serverless
           equivalent,
           which takes a ``backup_id`` rather than a name.
        """
        require_non_empty("name", name)
        logger.info("Deleting collection %r", name)
        self._http.delete(f"/collections/{quote(name, safe='')}")
        logger.debug("Deleted collection %r", name)
