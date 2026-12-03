"""CollectionList wrapper for collection listing responses."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from pinecone.models._display import IncompatibleDisplay
from pinecone.models.collections.model import CollectionModel
from pinecone.models.incompatible import IncompatibleCollection


class CollectionList(IncompatibleDisplay):
    """The collections in a project, as returned by
    :meth:`Collections.list() <pinecone.client.collections.Collections.list>`.

    Iterating yields :class:`~pinecone.models.collections.model.CollectionModel`
    objects. ``len()`` and integer indexing work too, and there is no
    pagination to follow. Collections this API version cannot describe are
    left out of the items and listed in :attr:`incompatible`.

    Examples:
        >>> collections = pc.collections.list()
        >>> len(collections)
        2
        >>> collections[0].name
        'movie-embeddings-snapshot'
    """

    def __init__(
        self,
        collections: list[CollectionModel],
        *,
        incompatible: list[IncompatibleCollection] | None = None,
    ) -> None:
        self._collections = collections
        self._incompatible = incompatible if incompatible is not None else []

    @property
    def incompatible(self) -> list[IncompatibleCollection]:
        """Collections in the project that this API version cannot describe.

        They are left out of iteration, ``len()`` and :meth:`names`. Each
        entry names the API versions that can describe it. Empty when there
        are none, never ``None``.

        Examples:
            >>> [c.name for c in pc.collections.list().incompatible]
            ['archive-2025']
        """
        return self._incompatible

    def __iter__(self) -> Iterator[CollectionModel]:
        return iter(self._collections)

    def __len__(self) -> int:
        return len(self._collections)

    def __getitem__(self, index: int) -> CollectionModel:
        return self._collections[index]

    def to_dict(self) -> dict[str, Any]:
        """Return the list as a serializable dict.

        Returns:
            dict[str, Any]: A dict with a ``"data"`` key containing a list of collection
            dicts, each produced by :meth:`CollectionModel.to_dict()
            <pinecone.models.collections.model.CollectionModel.to_dict>`, and,
            when :attr:`incompatible` is not empty, an ``"incompatible"`` key
            with one dict per entry.

        Examples:
            >>> collections = pc.collections.list()
            >>> payload = collections.to_dict()
            >>> [c["name"] for c in payload["data"]]
            ['movie-embeddings-snapshot', 'product-catalog-snapshot']
            >>> sorted(payload["data"][0])
            ['dimension', 'environment', 'name', 'size', 'status', 'vector_count']
        """
        result: dict[str, Any] = {"data": [c.to_dict() for c in self._collections]}
        if self._incompatible:
            result["incompatible"] = [c.to_dict() for c in self._incompatible]
        return result

    def names(self) -> list[str]:
        """Return just the collection names, in the order the API returned them.

        Examples:
            >>> pc.collections.list().names()
            ['movie-embeddings-snapshot', 'product-catalog-snapshot']
        """
        return [c.name for c in self._collections]

    def _items_repr(self) -> str:
        summaries = ", ".join(f"<name={c.name!r}, status={c.status!r}>" for c in self._collections)
        return f"[{summaries}]"
