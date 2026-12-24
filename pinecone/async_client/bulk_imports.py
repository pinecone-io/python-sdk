"""AsyncBulkImports resource: start, describe, cancel, and list an index's bulk imports."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pinecone._internal.adapters.imports_adapter import ImportsAdapter
from pinecone._internal.imports_helpers import (
    import_path,
    list_imports_params,
    start_import_body,
)
from pinecone._internal.keyword_only import keyword_only_methods
from pinecone.models.pagination import AsyncPaginator, Page

if TYPE_CHECKING:
    from pinecone._internal.http_client import AsyncHTTPClient
    from pinecone.models.imports.list import ImportList
    from pinecone.models.imports.model import ImportModel, StartImportResponse

logger = logging.getLogger(__name__)


@keyword_only_methods
class AsyncBulkImports:
    """Start, describe, cancel, and list the bulk imports of one index.

    A bulk import loads vectors from Parquet files in cloud storage. It runs on the
    server, so no client connection stays open. Every method here is keyword-only.

    Accessed via
    :attr:`AsyncIndex.bulk_imports <pinecone.async_client.async_index.AsyncIndex.bulk_imports>`.
    Not constructed directly; the parent
    :class:`~pinecone.async_client.async_index.AsyncIndex` builds and caches its own
    instance on first access.

    Examples:
        .. code-block:: python

            from pinecone import AsyncPinecone

            async with AsyncPinecone(api_key="your-api-key") as pc:
                idx = await pc.index(name="article-search")
                operation = await idx.bulk_imports.start(uri="s3://acme-exports/articles/")
                import_op = await idx.bulk_imports.describe(id=operation.id)
                print(import_op.status)
    """

    def __init__(self, *, http: AsyncHTTPClient) -> None:
        self._http = http

    def __repr__(self) -> str:
        return "AsyncBulkImports()"

    async def start(
        self,
        *,
        uri: str,
        error_mode: str | None = None,
        integration_id: str | None = None,
        timeout: float | None = None,
    ) -> StartImportResponse:
        """Start a server-side bulk import of vectors from cloud storage.

        Returns as soon as the server accepts the import, not when it finishes: poll
        :meth:`describe` for the outcome. Imports work on indexes created with
        ``dimension``/``metric`` and on document indexes; the server refuses them on an
        index with integrated embedding (a legacy integrated index, or a document index
        with an ``embed`` field).

        Args:
            uri (str): Directory prefix holding the Parquet files, not a single
                file. Three forms are accepted: ``s3://`` for Amazon S3,
                ``gs://`` for Google Cloud Storage, and an ``https://`` URL
                naming an Azure Blob Storage container. ``s3://`` additionally
                requires that the index itself be hosted on AWS.
            error_mode (str | None): How to handle a record the import cannot
                read. ``"continue"`` skips it and imports the rest; ``"abort"``
                ends the whole import at the first such record. Case-insensitive.
                Defaults to ``"abort"`` when omitted, so an unreadable record
                fails the import unless you opt into skipping.
            integration_id (str | None): ID of a storage integration in your
                project that grants Pinecone read access to a private bucket. Its
                cloud provider must match the scheme of *uri*.
            timeout (float | None): Per-request timeout in seconds, e.g. ``10.0``.
                Overrides the client-level default for this call only.

        Returns:
            :class:`~pinecone.models.imports.model.StartImportResponse` with ``id``, the
            handle the other import methods take.

        Raises:
            :exc:`PineconeValueError`: If *error_mode* is blank. Raised before
                any HTTP request is made. A mode this SDK does not list is sent as
                given, lowercased, and the server decides.
            :exc:`PineconeTypeError`: If *error_mode* is not a string.
            :exc:`ApiError`: If the server rejects *uri* (for example, an
                ``s3://`` URI on an index not hosted on AWS) or the index uses
                integrated embedding.
            :exc:`PineconeTimeoutError` or :exc:`PineconeConnectionError`: If the
                request fails in transit. ``start`` does not automatically retry a
                request that may already have reached the server: check :meth:`list`
                before calling again.

        Examples:
            The call returns the moment the import is accepted:

            .. code-block:: python

                operation = await idx.bulk_imports.start(uri="s3://acme-exports/articles/")

            Waiting it out is on you; three of the five statuses are terminal:

            .. code-block:: python

                import asyncio

                import_op = await idx.bulk_imports.describe(id=operation.id)
                while import_op.status not in ("Completed", "Failed", "Cancelled"):
                    await asyncio.sleep(10)
                    import_op = await idx.bulk_imports.describe(id=operation.id)
                print(import_op.status, import_op.records_imported)

            ``error_mode="continue"`` finishes the import around records it cannot
            read, rather than stopping at the first one:

            .. code-block:: python

                operation = await idx.bulk_imports.start(
                    uri="s3://acme-exports/articles/",
                    error_mode="continue",
                )

        .. note::
           *uri* must name a directory of Parquet files following Pinecone's import
           schema. See the
           `import guide <https://docs.pinecone.io/guides/data/understanding-imports>`_
           for that schema and the supported storage formats.

        .. seealso::
           - :meth:`describe`: progress and the terminal status.
           - :meth:`cancel`: stops an import that is still running.
        """
        from pinecone._internal.http_client import NO_RETRY_AFTER_SEND

        body = start_import_body(uri, error_mode, integration_id)
        logger.info("Starting bulk import from %s", uri)
        response = await self._http.post(
            "/bulk/imports", timeout=timeout, json=body, extensions={NO_RETRY_AFTER_SEND: True}
        )
        return ImportsAdapter.to_start_import_response(response.content)

    async def describe(self, *, id: str | int, timeout: float | None = None) -> ImportModel:
        """Describe a bulk import operation by ID.

        Args:
            id (str | int): The ``id`` :meth:`start` returned, e.g. ``"1"``. An
                ``int`` is accepted and converted to a string.
            timeout (float | None): Per-request timeout in seconds, e.g. ``10.0``.
                Overrides the client-level default for this call only.

        Returns:
            :class:`~pinecone.models.imports.model.ImportModel` with ``status``
            (``"Pending"``, ``"InProgress"``, ``"Failed"``, ``"Completed"``, or
            ``"Cancelled"``; the last three are terminal), ``percent_complete``,
            ``records_imported``, ``uri``, and ``error`` when it failed.

        Raises:
            :exc:`PineconeTypeError`: If *id* is neither a ``str`` nor an ``int``.
            :exc:`PineconeValueError`: If *id* is empty or too long. Raised
                before any HTTP request is made.

        Examples:
            Read ``error`` only once ``status`` is ``"Failed"``; it is ``None`` otherwise.

            .. code-block:: python

                import_op = await idx.bulk_imports.describe(id="1")
                print(import_op.status, import_op.percent_complete)
                if import_op.status == "Failed":
                    print(import_op.error)

        .. seealso::
           :meth:`list`: every import on the index, when you do not have an ``id``.
        """
        path = import_path(id)
        logger.info("Describing import %s", id)
        response = await self._http.get(path, timeout=timeout)
        return ImportsAdapter.to_import_model(response.content)

    async def cancel(self, *, id: str | int, timeout: float | None = None) -> None:
        """Cancel a bulk import operation by ID.

        Records already imported stay in the index.

        Args:
            id (str | int): The ``id`` :meth:`start` returned, e.g. ``"1"``. An
                ``int`` is accepted and converted to a string.
            timeout (float | None): Per-request timeout in seconds, e.g. ``10.0``.
                Overrides the client-level default for this call only.

        Returns:
            None. Poll :meth:`describe` to see the import reach ``"Cancelled"``.

        Raises:
            :exc:`PineconeTypeError`: If *id* is neither a ``str`` nor an ``int``.
            :exc:`PineconeValueError`: If *id* is empty or too long. Raised
                before any HTTP request is made.

        Examples:
            .. code-block:: python

                await idx.bulk_imports.cancel(id="1")

        .. seealso::
           :meth:`list`: every import on the index, when you do not have an ``id``.
        """
        path = import_path(id)
        logger.info("Cancelling import %s", id)
        await self._http.delete(path, timeout=timeout)

    async def list_paginated(
        self,
        *,
        limit: int | None = None,
        pagination_token: str | None = None,
        timeout: float | None = None,
    ) -> ImportList:
        """Fetch one page of bulk imports, holding the token yourself.

        :meth:`list` walks the pages for you; use this one when you need to persist
        the token between calls.

        Args:
            limit (int | None): Maximum number of imports in this page, e.g.
                ``10``. ``None`` (default) lets the server choose.
            pagination_token (str | None): ``pagination.next`` from the previous
                response. ``None`` (default) fetches the first page.
            timeout (float | None): Per-request timeout in seconds, e.g. ``10.0``.
                Overrides the client-level default for this call only.

        Returns:
            :class:`~pinecone.models.imports.list.ImportList` you can iterate for this
            page's :class:`~pinecone.models.imports.model.ImportModel` objects, with
            ``pagination.next`` holding the token for the following page.
            ``pagination`` is ``None`` on the last page.

        Examples:
            .. code-block:: python

                page = await idx.bulk_imports.list_paginated(limit=10)
                for import_op in page:
                    print(import_op.id, import_op.status)
                next_token = page.pagination.next if page.pagination else None

        .. seealso::
           - :meth:`list`: the same listing with the token handled for you.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             how the SDK pages generally.
        """
        logger.info("Listing imports")
        response = await self._http.get(
            "/bulk/imports", timeout=timeout, params=list_imports_params(limit, pagination_token)
        )
        return ImportsAdapter.to_import_list(response.content)

    def list(
        self,
        *,
        limit: int | None = None,
        pagination_token: str | None = None,
        timeout: float | None = None,
    ) -> AsyncPaginator[ImportModel]:
        """List every bulk import on this index, following pagination lazily.

        Nothing is requested until you iterate, and each page is fetched only once the
        previous one runs out.

        Args:
            limit (int | None): Maximum number of imports the server returns
                **per page**, e.g. ``10``. This tunes the page size, not the total: the
                paginator follows every page. ``None`` (default) lets the server
                choose. To stop early, break out of the loop.
            pagination_token (str | None): Token from an earlier listing to resume
                from, rather than starting at the first page.
            timeout (float | None): Per-request timeout in seconds, applied to each
                page request. Overrides the client-level default for this call only.

        Returns:
            :class:`~pinecone.models.pagination.AsyncPaginator` over
            :class:`~pinecone.models.imports.model.ImportModel` objects.

        Raises:
            :exc:`ApiError`: If a page request fails. Raised while iterating, so the
                imports already yielded are still yours.

        Examples:
            .. code-block:: python

                async for import_op in idx.bulk_imports.list():
                    print(import_op.id, import_op.status, import_op.uri)

        .. seealso::
           - :meth:`list_paginated`: one page, with the token in your hands.
           - :meth:`describe`: one import, when you know its ``id``.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             how the SDK pages generally.
        """

        async def fetch_page(token: str | None) -> Page[ImportModel]:
            page = await self.list_paginated(limit=limit, pagination_token=token, timeout=timeout)
            return Page(
                items=[*page],
                pagination_token=page.pagination.next if page.pagination else None,
            )

        return AsyncPaginator(fetch_page=fetch_page, initial_token=pagination_token)
