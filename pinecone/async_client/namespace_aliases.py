"""Namespace aliases: stable names that reads resolve to another namespace."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from pinecone._internal.keyword_only import keyword_only_methods
from pinecone._internal.validation import (
    require_non_empty,
    require_str,
    require_valid_alias_list_limit,
)
from pinecone.errors.exceptions import PineconeValueError
from pinecone.models.namespaces.models import (
    ListNamespaceAliasesResponse,
    NamespaceAliasDescription,
)

if TYPE_CHECKING:
    from pinecone._internal.adapters.vectors_adapter import VectorsAdapter
    from pinecone._internal.http_client import AsyncHTTPClient

logger = logging.getLogger(__name__)


@keyword_only_methods(raises=PineconeValueError)
class AsyncNamespaceAliases:
    """Namespace alias operations on one index.

    An alias is a second name for a namespace. Reads that use it are served from the
    namespace it points at, its target, so your code keeps one name while you move the
    alias between namespaces with :meth:`update`. Writes that name an alias are
    rejected.

    Accessed via
    :attr:`~pinecone.async_client.async_index.AsyncIndex.namespace_aliases`; not
    constructed directly. Every method is keyword-only.

    :meth:`create`, :meth:`update` and :meth:`delete` wait until every read sees the
    change, so they take longer than other data-plane calls. One that times out may
    still have applied, and the SDK retries requests that fail in transit. See
    `Retries and resilience <https://sdk.pinecone.io/python/guides/retries.html>`__.

    Examples:
        .. code-block:: python

            from pinecone import AsyncPinecone

            async with AsyncPinecone(api_key="your-api-key") as pc:
                idx = await pc.index(name="movie-search")
                await idx.namespace_aliases.create(
                    name="movies", target_namespace="movies-2026-09"
                )
                await idx.namespace_aliases.update(
                    name="movies", target_namespace="movies-2026-10"
                )
    """

    def __init__(self, *, http: AsyncHTTPClient, adapter: VectorsAdapter) -> None:
        self._http = http
        self._adapter = adapter

    def __repr__(self) -> str:
        return "AsyncNamespaceAliases()"

    async def create(
        self,
        *,
        name: str,
        target_namespace: str,
        timeout: float | None = None,
    ) -> NamespaceAliasDescription:
        """Create an alias that resolves to an existing namespace.

        Reads that name the alias are served from its target namespace, so your code can
        address a stable name while you move it between namespaces with :meth:`update`.
        Writes that name an alias are rejected. Returns once reads through the alias are
        served from the target.

        Args:
            name (str): Name for the alias, e.g. ``"movies"``. Aliases and namespaces
                share one set of names: it cannot be the name of an existing namespace or
                alias, and no namespace can be created under it later.
            target_namespace (str): The namespace the alias resolves to, e.g.
                ``"movies-2026-09"``. It must already exist and be active, and it cannot
                be another alias. Pass ``"__default__"`` for the default namespace.
            timeout (float | None): Per-request timeout in seconds. Overrides the
                client-level default for this call only.

        Returns:
            :class:`~pinecone.models.namespaces.models.NamespaceAliasDescription` with
            the alias ``name``, its ``target_namespace``, and ``created_at`` and
            ``updated_at`` timestamps.

        Raises:
            :exc:`PineconeValueError`: If *name* is empty or blank. Raised before any request is
                sent.
            :exc:`ConflictError`: The name belongs to another alias or to a namespace.
                The SDK retries requests that fail in transit, so this can also mean an
                earlier attempt of this call created the alias: when ``reason`` is
                ``"ALIAS_ALREADY_EXISTS"`` and ``details["target_namespace"]`` equals
                *target_namespace*, the alias exists and points where you asked.
            :exc:`FailedPreconditionError`: The target can't be used. It doesn't exist,
                isn't active yet, or is itself an alias, or the index has no room for
                another alias. ``reason`` says which. If the target isn't active yet,
                the same call succeeds once it is.

        Examples:
            .. code-block:: python

                alias = await idx.namespace_aliases.create(
                    name="movies", target_namespace="movies-2026-09"
                )
                print(alias.name, alias.target_namespace)

        .. seealso::
           - :meth:`update`: move an existing alias to another
             namespace.
           - :meth:`index.namespaces.create()
             <pinecone.async_client.namespaces.AsyncNamespaces.create>`: create the
             namespace an alias points at.
        """
        require_non_empty("name", name)
        require_str("target_namespace", target_namespace)

        logger.info("Creating namespace alias %r -> %r", name, target_namespace)
        response = await self._http.post(
            "/namespace-aliases",
            json={"name": name, "target_namespace": target_namespace},
            timeout=timeout,
        )
        return self._adapter.to_namespace_alias_description(response.content)

    async def describe(
        self,
        *,
        name: str,
        timeout: float | None = None,
    ) -> NamespaceAliasDescription:
        """Describe a namespace alias and the namespace it resolves to.

        To see every alias, or every alias that points at one namespace, use
        :meth:`list`.

        Args:
            name (str): Name of the alias to describe, e.g. ``"movies"``.
            timeout (float | None): Per-request timeout in seconds. Overrides the
                client-level default for this call only.

        Returns:
            :class:`~pinecone.models.namespaces.models.NamespaceAliasDescription` with
            the alias ``name``, its ``target_namespace``, and ``created_at`` and
            ``updated_at`` timestamps.

        Raises:
            :exc:`PineconeValueError`: If *name* is empty or blank. Raised before any request is
                sent.
            :exc:`NotFoundError`: No alias of that name exists on the index.

        Examples:
            .. code-block:: python

                alias = await idx.namespace_aliases.describe(name="movies")
                print(alias.target_namespace)

        .. seealso::
           :meth:`list`: every alias, a page of descriptions per
           request.
        """
        require_non_empty("name", name)

        logger.info("Describing namespace alias %r", name)
        response = await self._http.get(
            f"/namespace-aliases/{quote(name, safe='')}", timeout=timeout
        )
        return self._adapter.to_namespace_alias_description(response.content)

    async def update(
        self,
        *,
        name: str,
        target_namespace: str,
        timeout: float | None = None,
    ) -> NamespaceAliasDescription:
        """Point an existing alias at a different namespace.

        The switch is atomic: if the new target is rejected, the alias keeps its current
        target. Reads through the alias that start after this returns are served from the
        new target, so no polling is needed. Calling it again with the same target is
        harmless.

        Args:
            name (str): Name of the alias to repoint, e.g. ``"movies"``.
            target_namespace (str): The namespace the alias resolves to after this call,
                e.g. ``"movies-2026-10"``. It must already exist and be active, and it
                cannot be another alias. Pass ``"__default__"`` for the default
                namespace.
            timeout (float | None): Per-request timeout in seconds. Overrides the
                client-level default for this call only.

        Returns:
            :class:`~pinecone.models.namespaces.models.NamespaceAliasDescription` with
            the new ``target_namespace``. ``updated_at`` advances on every repoint,
            including one to the alias's current target.

        Raises:
            :exc:`PineconeValueError`: If *name* is empty or blank. Raised before any request is
                sent.
            :exc:`NotFoundError`: No alias of that name exists on the index.
            :exc:`FailedPreconditionError`: The new target can't be used. It doesn't
                exist, isn't active yet, or is itself an alias. ``reason`` says which. If
                the target isn't active yet, the same call succeeds once it is.

        Examples:
            .. code-block:: python

                alias = await idx.namespace_aliases.update(
                    name="movies", target_namespace="movies-2026-10"
                )
                print(alias.target_namespace)

        .. seealso::
           :meth:`create`: create the alias in the first place.
        """
        require_non_empty("name", name)
        require_str("target_namespace", target_namespace)

        logger.info("Repointing namespace alias %r -> %r", name, target_namespace)
        response = await self._http.patch(
            f"/namespace-aliases/{quote(name, safe='')}",
            json={"target_namespace": target_namespace},
            timeout=timeout,
        )
        return self._adapter.to_namespace_alias_description(response.content)

    async def delete(
        self,
        *,
        name: str,
        timeout: float | None = None,
    ) -> None:
        """Delete a namespace alias, leaving its target namespace and data in place.

        Reads that still name the alias afterwards are treated as reads of a namespace
        that does not exist: they return empty results rather than an error, so move
        readers off the alias first. Returns once reads that name the alias no longer
        resolve it.

        Args:
            name (str): Name of the alias to delete, e.g. ``"movies-staging"``.
            timeout (float | None): Per-request timeout in seconds. Overrides the
                client-level default for this call only.

        Returns:
            None. A successful delete returns no payload.

        Raises:
            :exc:`PineconeValueError`: If *name* is empty or blank. Raised before any request is
                sent.
            :exc:`NotFoundError`: No alias of that name exists. The SDK retries
                requests that fail in transit, so this can also mean an earlier attempt
                of this call deleted it. Either way the alias is gone.

        Examples:
            .. code-block:: python

                await idx.namespace_aliases.delete(name="movies-staging")

        .. seealso::
           :meth:`index.namespaces.delete()
           <pinecone.async_client.namespaces.AsyncNamespaces.delete>`:
           delete a namespace and its data. A namespace that an alias points at cannot
           be deleted until the alias is repointed or deleted.
        """
        require_non_empty("name", name)

        logger.info("Deleting namespace alias %r", name)
        await self._http.delete(f"/namespace-aliases/{quote(name, safe='')}", timeout=timeout)

    async def list_paginated(
        self,
        *,
        prefix: str | None = None,
        target_namespace: str | None = None,
        limit: int | None = None,
        pagination_token: str | None = None,
        timeout: float | None = None,
    ) -> ListNamespaceAliasesResponse:
        """Fetch one page of namespace aliases, holding the token yourself.

        :meth:`list` walks the pages for you; reach for this one when
        you need to persist the token between calls or hand it to a caller of your own.

        Args:
            prefix (str | None): Return only aliases whose names start with this prefix,
                e.g. ``"movies"``. ``None`` (default) matches every alias.
            target_namespace (str | None): Return only aliases that resolve to this
                namespace, e.g. ``"movies-2026-09"``. Pass ``"__default__"`` for the
                default namespace. Combines with *prefix*.
            limit (int | None): Maximum number of aliases in this page, e.g. ``50``.
                ``None`` (default) lets the server choose. The server enforces the
                page-size limit and rejects a value outside it with :exc:`ApiError`.
            pagination_token (str | None): ``pagination.next`` from the previous
                response. ``None`` (default) fetches the first page. The token carries
                the filters it was issued for; repeat them unchanged or leave them out.
            timeout (float | None): Per-request timeout in seconds. Overrides the
                client-level default for this call only.

        Returns:
            :class:`~pinecone.models.namespaces.models.ListNamespaceAliasesResponse`
            with ``namespace_aliases`` (each a
            :class:`~pinecone.models.namespaces.models.NamespaceAliasDescription`),
            ``total_count`` across every page, and ``pagination``, which is ``None`` on
            the last page.

        Raises:
            :exc:`PineconeTypeError`: If *limit* is not an integer. Raised before any
                request is sent.
            :exc:`PineconeValueError`: If *limit* is negative or above ``2**32 - 1``, values
                the request can't carry. Raised before any request is sent.

        Examples:
            .. code-block:: python

                response = await idx.namespace_aliases.list_paginated(
                    target_namespace="movies-2026-09"
                )
                print([alias.name for alias in response], response.total_count)

        .. seealso::
           - :meth:`list`: the same listing with the token handled
             for you.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             how the SDK pages generally.
        """
        if limit is not None:
            require_valid_alias_list_limit("limit", limit)
        params: dict[str, Any] = {}
        if prefix is not None:
            params["prefix"] = prefix
        if target_namespace is not None:
            params["target_namespace"] = target_namespace
        if limit is not None:
            params["limit"] = limit
        if pagination_token is not None:
            params["paginationToken"] = pagination_token

        logger.info("Listing namespace aliases")
        response = await self._http.get("/namespace-aliases", params=params, timeout=timeout)
        return self._adapter.to_list_namespace_aliases_response(response.content)

    async def list(
        self,
        *,
        prefix: str | None = None,
        target_namespace: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[ListNamespaceAliasesResponse]:
        """List every namespace alias, a page at a time.

        Yields one
        :class:`~pinecone.models.namespaces.models.ListNamespaceAliasesResponse` per
        page, ordered by alias name, and follows the pagination tokens itself, so
        nothing is requested until you iterate.

        Args:
            prefix (str | None): Return only aliases whose names start with this prefix,
                e.g. ``"movies"``. ``None`` (default) matches every alias.
            target_namespace (str | None): Return only aliases that resolve to this
                namespace, e.g. ``"movies-2026-09"``. Pass ``"__default__"`` for the
                default namespace. Combines with *prefix*.
            limit (int | None): Maximum number of aliases per page, e.g. ``50``.
                ``None`` (default) lets the server choose. The server enforces the
                page-size limit and rejects a value outside it with :exc:`ApiError`.
            timeout (float | None): Per-request timeout in seconds, applied to each
                page's request.

        Yields:
            :class:`~pinecone.models.namespaces.models.ListNamespaceAliasesResponse` per
            page, each carrying ``namespace_aliases`` of
            :class:`~pinecone.models.namespaces.models.NamespaceAliasDescription`. A
            page with no aliases is skipped rather than yielded.

        Raises:
            :exc:`PineconeTypeError`: If *limit* is not an integer. Raised when
                iteration starts, before any request is sent.
            :exc:`PineconeValueError`: If *limit* is negative or above ``2**32 - 1``, values
                the request can't carry. Raised when iteration starts, before any
                request is sent.

        Examples:
            .. code-block:: python

                async for page in idx.namespace_aliases.list(prefix="movies"):
                    for alias in page:
                        print(alias.name, "->", alias.target_namespace)

        .. seealso::
           - :meth:`list_paginated`: one page, with the token in
             your hands.
           - :meth:`describe`: one alias, when you know its name.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             how the SDK pages generally.
        """
        pagination_token: str | None = None
        while True:
            page = await self.list_paginated(
                prefix=prefix,
                target_namespace=target_namespace,
                limit=limit,
                pagination_token=pagination_token,
                timeout=timeout,
            )
            if page.namespace_aliases:
                yield page
            if page.pagination is not None and page.pagination.next:
                pagination_token = page.pagination.next
            else:
                break
