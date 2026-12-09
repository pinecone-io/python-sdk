"""The sequence wrapper the legacy index listing returns."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

from pinecone.models._display import IncompatibleDisplay
from pinecone.models.incompatible import IncompatibleIndex
from pinecone.models.indexes.index import IndexModel

if TYPE_CHECKING:
    from pinecone.models.pagination import AsyncPaginator, Paginator


class IndexList(IncompatibleDisplay):
    """The indexes that the legacy ``pc.list_indexes()`` hands back.

    A thin sequence of :class:`~pinecone.models.indexes.index.IndexModel`:
    iterate it, subscript it, take its ``len()``, or call :meth:`names`. Not
    constructed directly.

    New code should call :meth:`pc.indexes.list()
    <pinecone.client.indexes.Indexes.list>`, which returns a
    :class:`~pinecone.models.pagination.Paginator` instead — the same
    iteration, without materialising every index up front.

    Indexes this API version cannot describe are left out of the items and
    listed in :attr:`incompatible`.

    Examples:
        >>> for idx in pc.list_indexes():
        ...     print(idx.name, idx.status.ready)
    """

    def __init__(
        self,
        indexes: list[IndexModel],
        *,
        incompatible: list[IncompatibleIndex] | None = None,
    ) -> None:
        self._indexes = indexes
        self._incompatible = incompatible if incompatible is not None else []

    @classmethod
    def _collect(cls, paginator: Paginator[IndexModel]) -> IndexList:
        items = paginator.to_list()
        return cls(items, incompatible=_incompatible_indexes(paginator.incompatible))

    @classmethod
    async def _collect_async(cls, paginator: AsyncPaginator[IndexModel]) -> IndexList:
        items = await paginator.to_list()
        return cls(items, incompatible=_incompatible_indexes(paginator.incompatible))

    @property
    def incompatible(self) -> list[IncompatibleIndex]:
        """Indexes in the project that this API version cannot describe.

        They are left out of iteration, ``len()`` and :meth:`names`. Each
        entry names the API versions that can describe it. Empty when there
        are none, never ``None``.

        Examples:
            >>> [i.name for i in pc.list_indexes().incompatible]
            ['docs-v2']
        """
        return self._incompatible

    @property
    def indexes(self) -> list[IndexModel]:
        """The underlying list, when you need a real ``list`` to hold on to."""
        return self._indexes

    def __iter__(self) -> Iterator[IndexModel]:
        return iter(self._indexes)

    def __len__(self) -> int:
        return len(self._indexes)

    def __getitem__(self, index: int) -> IndexModel:
        return self._indexes[index]

    def to_dict(self) -> dict[str, Any]:
        """Return the listing as nested plain dicts, for logging or JSON.

        Returns:
            A dict with a ``"data"`` key holding one entry per index, each
            the output of
            :meth:`IndexModel.to_dict
            <pinecone.models.indexes.index.IndexModel.to_dict>`, and, when
            :attr:`incompatible` is not empty, an ``"incompatible"`` key with
            one dict per entry.

        Examples:
            >>> list(pc.list_indexes().to_dict())
            ['data', 'incompatible']
        """
        result: dict[str, Any] = {"data": [i.to_dict() for i in self._indexes]}
        if self._incompatible:
            result["incompatible"] = [i.to_dict() for i in self._incompatible]
        return result

    def names(self) -> list[str]:
        """Just the index names, in the order the server returned them."""
        return [idx.name for idx in self._indexes]

    def _items_repr(self) -> str:
        summaries = ", ".join(
            f"<name={idx.name!r}, ready={idx.status.ready}>" for idx in self._indexes
        )
        return f"[{summaries}]"


def _incompatible_indexes(entries: Iterable[object]) -> list[IncompatibleIndex]:
    return [entry for entry in entries if isinstance(entry, IncompatibleIndex)]
