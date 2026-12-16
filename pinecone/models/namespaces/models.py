"""What the namespace and namespace-alias operations on an index hand back."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, overload

from msgspec import Struct

from pinecone.models._mixin import StructDictMixin
from pinecone.models.vectors.responses import Pagination


class NamespaceFieldConfig(StructDictMixin, Struct, kw_only=True):
    """Whether one metadata field is indexed for filtering.

    ``filterable`` defaults to ``False`` only so a response decodes when the server omits
    the flag. In a request the only accepted value is ``True``: to leave a field
    unindexed, omit it from ``fields`` rather than sending ``filterable=False``.

    Attributes:
        filterable: Whether the field is indexed and can appear in a filter.
    """

    filterable: bool = False


class NamespaceSchema(StructDictMixin, Struct, kw_only=True):
    """Which metadata fields a namespace indexes for filtering.

    Attributes:
        fields: Field name to its :class:`NamespaceFieldConfig`. A field absent here is
            stored but cannot be filtered on.
    """

    fields: dict[str, NamespaceFieldConfig] = {}


class IndexedFields(StructDictMixin, Struct, kw_only=True):
    """The indexed metadata field names, without the per-field configuration.

    Attributes:
        fields: The names of the fields that can appear in a filter.
    """

    fields: list[str] = []


class NamespaceDescription(StructDictMixin, Struct, kw_only=True):
    """One namespace: its name, how much is in it, and which fields it indexes.

    Attributes:
        name: The namespace's name. The default namespace, the one requests address
            when they omit a namespace, is reported as ``"__default__"``.
        record_count: Records in the namespace. Eventually consistent, so a record you
            just wrote may not be counted yet.
        schema: Which metadata fields are indexed for filtering, or ``None`` when the
            namespace has no schema.
        indexed_fields: The same field names without the per-field configuration, or
            ``None``.
        size_bytes: The approximate size of the namespace's data, in bytes. Deleted
            data may be counted for a while after the delete. Reads 0 when the server reports no
            size, so a 0 does not by itself mean the namespace is empty.
    """

    name: str = ""
    record_count: int = 0
    schema: NamespaceSchema | None = None
    indexed_fields: IndexedFields | None = None
    size_bytes: int = 0

    def __getitem__(self, key: str) -> Any:
        """Read a field by name, so ``ns["name"]`` works as well as ``ns.name``.

        Raises:
            KeyError: If *key* is not one of this model's fields.
        """
        if key not in self.__struct_fields__:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        """Report whether *key* names a field on this description."""
        return key in self.__struct_fields__


class ListNamespacesResponse(StructDictMixin, Struct, kw_only=True):
    """One page of namespace descriptions.

    Iterable and sized directly, so ``for ns in response`` and ``len(response)`` walk this
    page. ``total_count`` counts every matching namespace, not just this page. To fetch
    the rest, follow ``pagination`` until it is ``None``.

    Attributes:
        namespaces: The :class:`NamespaceDescription` entries on this page.
        pagination: Token for the next page, or ``None`` when this is the last page.
        total_count: Namespaces matching the request, across every page, or
            ``None`` when the server does not report it.

    .. seealso::
       `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
       the paging loop used across the SDK.
    """

    namespaces: list[NamespaceDescription] = []
    pagination: Pagination | None = None
    total_count: int | None = None

    @overload
    def __getitem__(self, key: int) -> NamespaceDescription: ...

    @overload
    def __getitem__(self, key: str) -> Any: ...

    def __getitem__(self, key: int | str) -> Any:
        """Index into the page's namespaces, or read a field by name.

        Args:
            key (int | str): An integer position in ``namespaces``, or the name of a field
                on this response.

        Returns:
            The :class:`NamespaceDescription` at that position, or the named field's value.

        Raises:
            KeyError: If a string *key* does not name a field.
            IndexError: If an integer *key* is past the end of this page.
        """
        if isinstance(key, int):
            return self.namespaces[key]
        if key not in self.__struct_fields__:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        """Report field-name membership for a string, and namespace membership otherwise."""
        if isinstance(key, str):
            return key in self.__struct_fields__
        return key in self.namespaces

    def __len__(self) -> int:
        return len(self.namespaces)

    def __iter__(self) -> Iterator[NamespaceDescription]:  # type: ignore[override]
        return iter(self.namespaces)


class NamespaceAliasDescription(StructDictMixin, Struct, kw_only=True):
    """One namespace alias and the namespace it resolves to.

    Reads that name the alias are served from ``target_namespace``. Writes that name it
    are rejected, so write to the target namespace directly.

    Attributes:
        name: The alias's name. Fixed once the alias is created.
        target_namespace: The namespace the alias resolves to. The default namespace is
            reported as ``"__default__"``.
        created_at: When the alias was created, as an RFC 3339 timestamp string.
        updated_at: When the alias was last repointed, as an RFC 3339 timestamp string.
            Equals ``created_at`` until the first repoint, and advances on every repoint,
            including one to the alias's current target.
    """

    name: str
    target_namespace: str
    created_at: str
    updated_at: str

    def __getitem__(self, key: str) -> Any:
        """Read a field by name, so ``alias["name"]`` works as well as ``alias.name``.

        Raises:
            KeyError: If *key* is not one of this model's fields.
        """
        if key not in self.__struct_fields__:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        """Report whether *key* names a field on this description."""
        return key in self.__struct_fields__


class ListNamespaceAliasesResponse(StructDictMixin, Struct, kw_only=True):
    """One page of namespace aliases, ordered by name.

    Iterable and sized directly, so ``for alias in response`` and ``len(response)`` walk
    this page. ``total_count`` counts every alias matching the request's filters, not just
    this page. To fetch the rest, follow ``pagination`` until it is ``None``.

    Attributes:
        namespace_aliases: The :class:`NamespaceAliasDescription` entries on this page.
        pagination: Token for the next page, or ``None`` when this is the last page.
        total_count: Aliases matching the request's filters, across every page. It can
            change between pages while aliases are being created or deleted.

    .. seealso::
       `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
       the paging loop used across the SDK.
    """

    namespace_aliases: list[NamespaceAliasDescription] = []
    pagination: Pagination | None = None
    total_count: int

    @overload
    def __getitem__(self, key: int) -> NamespaceAliasDescription: ...

    @overload
    def __getitem__(self, key: str) -> Any: ...

    def __getitem__(self, key: int | str) -> Any:
        """Index into the page's aliases, or read a field by name.

        Args:
            key (int | str): An integer position in ``namespace_aliases``, or the name of
                a field on this response.

        Returns:
            The :class:`NamespaceAliasDescription` at that position, or the named field's
            value.

        Raises:
            KeyError: If a string *key* does not name a field.
            IndexError: If an integer *key* is past the end of this page.
        """
        if isinstance(key, int):
            return self.namespace_aliases[key]
        if key not in self.__struct_fields__:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        """Report field-name membership for a string, and alias membership otherwise."""
        if isinstance(key, str):
            return key in self.__struct_fields__
        return key in self.namespace_aliases

    def __len__(self) -> int:
        return len(self.namespace_aliases)

    def __iter__(self) -> Iterator[NamespaceAliasDescription]:  # type: ignore[override]
        return iter(self.namespace_aliases)
