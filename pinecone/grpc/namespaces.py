"""Namespaces resource for the gRPC index: create, describe, delete, and list namespaces."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from pinecone._internal.keyword_only import keyword_only_methods
from pinecone._internal.validation import (
    require_creatable_namespace_name,
    require_valid_namespace_limit,
    require_valid_namespace_name,
    require_valid_namespace_prefix,
    require_valid_namespace_schema,
)
from pinecone.errors.exceptions import PineconeValueError
from pinecone.models.namespaces.models import (
    IndexedFields,
    ListNamespacesResponse,
    NamespaceDescription,
    NamespaceFieldConfig,
    NamespaceSchema,
)
from pinecone.models.vectors.responses import Pagination

if TYPE_CHECKING:
    from pinecone.grpc._protocol import GrpcChannelProtocol

logger = logging.getLogger(__name__)


def _dict_to_namespace_description(data: dict[str, Any]) -> NamespaceDescription:
    """Convert a GrpcChannel namespace dict to a NamespaceDescription model.

    Shared by ``GrpcNamespaces.create``, ``describe``, and ``list_paginated``
    to convert the dict payload returned by the Rust-backed GrpcChannel into a
    typed NamespaceDescription, including optional schema and indexed_fields.

    ``indexed_fields`` arrives as a bare list of names here, where the REST JSON
    nests the same names under a ``fields`` key — see
    ``namespace_description_to_py_dict`` in rust/src/transport.rs. Both shapes
    have to produce the same model, so the two readers cannot be collapsed.
    """
    schema: NamespaceSchema | None = None
    raw_schema = data.get("schema")
    if raw_schema is not None:
        schema = NamespaceSchema(
            fields={
                k: NamespaceFieldConfig(filterable=v["filterable"])
                for k, v in raw_schema.get("fields", {}).items()
            }
        )

    indexed_fields: IndexedFields | None = None
    raw_indexed = data.get("indexed_fields")
    if raw_indexed is not None:
        indexed_fields = IndexedFields(fields=list(raw_indexed))

    return NamespaceDescription(
        name=data.get("name", ""),
        record_count=data.get("record_count", 0),
        schema=schema,
        indexed_fields=indexed_fields,
        size_bytes=data.get("size_bytes", 0),
    )


@keyword_only_methods(raises=PineconeValueError)
class GrpcNamespaces:
    """Create, describe, delete, and list the namespaces of one index over gRPC.

    Accessed via :attr:`GrpcIndex.namespaces <pinecone.grpc.GrpcIndex.namespaces>`.
    Not constructed directly; the parent :class:`~pinecone.grpc.GrpcIndex` builds
    and caches its own instance on first access. Every method here is keyword-only.

    Examples:
        .. code-block:: python

            from pinecone import Pinecone

            pc = Pinecone(api_key="your-api-key")
            idx = pc.index(name="movie-recommendations", grpc=True)
            idx.namespaces.create(name="movies-en")
            for page in idx.namespaces.list(prefix="movies-"):
                for ns in page.namespaces:
                    print(ns.name, ns.record_count)
    """

    def __init__(self, *, channel: GrpcChannelProtocol) -> None:
        self._channel = channel

    def __repr__(self) -> str:
        return "GrpcNamespaces()"

    def create(
        self,
        *,
        name: str,
        schema: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> NamespaceDescription:
        """Create a named namespace in the index.

        Optional: upserting into a name that does not exist yet creates the namespace.
        Create one explicitly when it must exist before any data lands in it, or to choose
        which metadata fields it indexes. Not idempotent: an existing name raises
        :exc:`~pinecone.errors.exceptions.ConflictError`.

        Args:
            name (str): Name for the new namespace, e.g. ``"movies-en"``. Must be
                non-empty ASCII without the NUL character, and no longer than the API's
                maximum name length. ``__default__`` is reserved and cannot be created.
                On an index created with ``dimension``/``metric`` it names the namespace
                requests address when they omit one, which always exists; on a document
                index, upserting documents into ``__default__`` creates it.
            schema (dict[str, Any] | None): Optional metadata-index configuration,
                ``{"fields": {<field>: {"filterable": True}}}``. Omitting it does not
                mean "index everything": the namespace inherits the index's own
                metadata-index configuration. Supply *schema* to index exactly the
                fields listed in this namespace. Each field must set ``filterable`` to
                ``True``; to leave a field unindexed, omit it from ``fields``.
            timeout (float | None): Per-call timeout in seconds.

        Returns:
            :class:`~pinecone.models.namespaces.models.NamespaceDescription` with the
            namespace ``name``, ``record_count``, ``schema``, ``indexed_fields`` and
            ``size_bytes``.

        Raises:
            :exc:`PineconeValueError`: If *name* violates the rules above, or *schema*
                is malformed. Raised before any request is sent.
            :exc:`ConflictError`: a namespace of that name already exists, or a
                namespace alias holds the name (``reason``
                ``"NAME_IN_USE_BY_ALIAS"``).

        Examples:
            .. code-block:: python

                ns = idx.namespaces.create(name="movies-en")
                print(ns.name, ns.record_count, ns.size_bytes)

            Naming the filterable fields up front overrides what the namespace would
            otherwise inherit from the index:

            .. code-block:: python

                ns = idx.namespaces.create(
                    name="movies-fr",
                    schema={"fields": {"genre": {"filterable": True}}},
                )
                print(ns.indexed_fields)

        .. seealso::
           - :meth:`describe`: the same description for a namespace that already
             exists.
           - :meth:`list`: the namespaces the index already has.
        """
        require_creatable_namespace_name("name", name)
        if schema is not None:
            require_valid_namespace_schema("schema", schema)

        logger.info("Creating namespace %r via gRPC", name)
        result = self._channel.create_namespace(name, schema, timeout_s=timeout)
        return _dict_to_namespace_description(result)

    def describe(
        self,
        *,
        name: str,
        timeout: float | None = None,
    ) -> NamespaceDescription:
        """Describe a namespace by name.

        Rate limited per index. To describe more than one namespace, use
        :meth:`list`, which returns a whole page of descriptions per request.

        Args:
            name (str): Name of the namespace to describe, e.g. ``"movies-en"``. Must
                be non-empty ASCII without the NUL character, and no longer than the
                API's maximum name length. On an index created with
                ``dimension``/``metric``, pass ``__default__`` to describe the namespace
                requests address when they omit one. On a document index ``__default__``
                is an ordinary name, so describing it raises
                :exc:`~pinecone.errors.exceptions.NotFoundError` until documents are
                upserted into it.
            timeout (float | None): Per-call timeout in seconds.

        Returns:
            :class:`~pinecone.models.namespaces.models.NamespaceDescription` with the
            namespace ``name``, ``record_count``, ``schema``, ``indexed_fields`` and
            ``size_bytes``. ``size_bytes`` is approximate.

        Raises:
            :exc:`PineconeValueError`: If *name* violates the rules above. Raised
                before any request is sent.
            :exc:`NotFoundError`: no namespace of that name exists on the index.
            :exc:`RateLimitError`: with ``status_code`` 429 when this operation's
                per-index limit was exceeded. Use :meth:`list` to describe many
                namespaces.

        Examples:
            .. code-block:: python

                ns = idx.namespaces.describe(name="movies-en")
                print(ns.name, ns.record_count, ns.size_bytes)

            On an index created with ``dimension``/``metric``, the namespace that
            unnamespaced requests address answers to ``__default__``:

            .. code-block:: python

                ns = idx.namespaces.describe(name="__default__")
                print(ns.record_count)

        .. seealso::
           :meth:`list`: every namespace, a page of descriptions per request.
        """
        require_valid_namespace_name("name", name)

        logger.info("Describing namespace %r via gRPC", name)
        result = self._channel.describe_namespace(name, timeout_s=timeout)
        return _dict_to_namespace_description(result)

    def delete(
        self,
        *,
        name: str,
        timeout: float | None = None,
    ) -> None:
        """Delete a namespace and everything in it.

        Irreversible: every record in the namespace is deleted, and the namespace itself
        stops existing. To empty a namespace but keep it, use
        :meth:`GrpcIndex.delete <pinecone.grpc.GrpcIndex.delete>` with ``delete_all=True``. A
        namespace that a namespace alias points at cannot be deleted until every such alias is
        repointed or deleted; find them with
        :meth:`namespace_aliases.list <pinecone.grpc.namespace_aliases.GrpcNamespaceAliases.list>`
        and its ``target_namespace`` filter.

        Args:
            name (str): Name of the namespace to delete, e.g. ``"movies-deprecated"``.
                Must be non-empty ASCII without the NUL character, and no longer than
                the API's maximum name length.
            timeout (float | None): Deadline in seconds for this call. It can only
                shorten the index's own ``timeout``, which also applies, so the
                shorter of the two fires.

        Returns:
            None. A successful delete returns no payload.

        Raises:
            :exc:`PineconeValueError`: If *name* violates the rules above. Raised
                before any request is sent.
            :exc:`NotFoundError`: no namespace of that name exists on the index.
            :exc:`FailedPreconditionError`: a namespace alias points at the namespace
                (``reason`` ``"NAMESPACE_TARGETED_BY_ALIAS"``). Repoint or delete
                the alias, then retry.

        Examples:
            .. code-block:: python

                idx.namespaces.delete(name="movies-deprecated")

        .. seealso::
           :meth:`GrpcIndex.delete <pinecone.grpc.GrpcIndex.delete>`: ``delete_all=True``
           empties a namespace and leaves it in place.
        """
        require_valid_namespace_name("name", name)

        logger.info("Deleting namespace %r via gRPC", name)
        self._channel.delete_namespace(name, timeout_s=timeout)

    def list_paginated(
        self,
        *,
        prefix: str | None = None,
        limit: int | None = None,
        pagination_token: str | None = None,
        timeout: float | None = None,
    ) -> ListNamespacesResponse:
        """Fetch one page of namespace descriptions, holding the token yourself.

        :meth:`list` walks the pages for you; reach for this one when you need to
        persist the token between calls or hand it to a caller of your own.

        Args:
            prefix (str | None): Return only namespaces whose names start with this
                prefix, e.g. ``"movies-"``. Same character rules as namespace names; the
                empty prefix matches every namespace.
            limit (int | None): Maximum number of namespaces in this page, e.g. ``50``.
                ``None`` (default) lets the server choose.
            pagination_token (str | None): ``pagination.next`` from the previous
                response. ``None`` (default) fetches the first page.
            timeout (float | None): Per-call timeout in seconds.

        Returns:
            :class:`~pinecone.models.namespaces.models.ListNamespacesResponse` with
            ``namespaces`` (each a
            :class:`~pinecone.models.namespaces.models.NamespaceDescription`),
            ``total_count`` across every page, and ``pagination``, whose ``next`` is
            ``None`` on the last page.

        Raises:
            :exc:`PineconeValueError`: If *prefix* or *limit* is out of range. Raised
                before any request is sent.

        Examples:
            .. code-block:: python

                response = idx.namespaces.list_paginated(prefix="movies-", limit=10)
                for ns in response.namespaces:
                    print(ns.name, ns.record_count, ns.size_bytes)
                next_token = response.pagination.next if response.pagination else None

        .. seealso::
           - :meth:`list`: the same listing with the token handled for you.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             how the SDK pages generally.
        """
        if prefix is not None:
            require_valid_namespace_prefix("prefix", prefix)
        if limit is not None:
            require_valid_namespace_limit("limit", limit)

        logger.info("Listing namespaces (paginated) via gRPC")
        result = self._channel.list_namespaces(
            prefix=prefix,
            limit=limit,
            pagination_token=pagination_token,
            timeout_s=timeout,
        )

        namespaces = [
            _dict_to_namespace_description(ns_data) for ns_data in result.get("namespaces", [])
        ]

        pagination: Pagination | None = None
        raw_pag = result.get("pagination")
        if raw_pag is not None:
            pagination = Pagination(next=raw_pag.get("next"))

        return ListNamespacesResponse(
            namespaces=namespaces,
            pagination=pagination,
            total_count=result.get("total_count"),
        )

    def list(
        self,
        *,
        prefix: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> Iterator[ListNamespacesResponse]:
        """List every namespace, a page at a time.

        Yields one :class:`~pinecone.models.namespaces.models.ListNamespacesResponse`
        per page and follows the pagination tokens itself, so nothing is requested until
        you iterate. Each page describes many namespaces in one request, so prefer this
        over repeated :meth:`describe` calls, which are rate limited per index.

        Args:
            prefix (str | None): Return only namespaces whose names start with this
                prefix, e.g. ``"movies-"``. Same character rules as namespace names; the
                empty prefix matches every namespace.
            limit (int | None): Maximum number of namespaces per page, e.g. ``50``.
                ``None`` (default) lets the server choose.
            timeout (float | None): Per-call timeout in seconds.

        Yields:
            :class:`~pinecone.models.namespaces.models.ListNamespacesResponse` per page,
            each carrying ``namespaces`` of
            :class:`~pinecone.models.namespaces.models.NamespaceDescription`. A page
            with no namespaces is skipped rather than yielded.

        Raises:
            :exc:`PineconeValueError`: If *prefix* or *limit* is out of range. Raised
                on first iteration, not at the call.

        Examples:
            .. code-block:: python

                for page in idx.namespaces.list(prefix="movies-"):
                    for ns in page.namespaces:
                        print(ns.name, ns.record_count, ns.size_bytes)

        .. seealso::
           - :meth:`list_paginated`: one page, with the token in your hands.
           - :meth:`describe`: one namespace, when you know its name.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             how the SDK pages generally.
        """
        pagination_token: str | None = None
        while True:
            page = self.list_paginated(
                prefix=prefix,
                limit=limit,
                pagination_token=pagination_token,
                timeout=timeout,
            )
            if page.namespaces:
                yield page
            if page.pagination is not None and page.pagination.next is not None:
                pagination_token = page.pagination.next
            else:
                break
