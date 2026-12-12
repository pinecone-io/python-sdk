"""Lazy cursors over paged listing endpoints.

The canonical account of the mechanics lives on :class:`Paginator`; the
narrative version, with async examples, is
`Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pinecone.models._display import IncompatibleDisplay, incompatible_suffix

if TYPE_CHECKING:
    from pinecone.models.incompatible import IncompatibleResource

T = TypeVar("T")


class Page(Generic[T]):
    """One page of results from a paginated listing.

    You meet a ``Page`` only when walking a listing page by page with
    :meth:`Paginator.pages`; iterating a :class:`Paginator` directly yields the
    items and hides pages entirely. Not constructed directly.

    Attributes:
        items (list): The results on this page, in the order the server
            returned them.
        pagination_token (str | None): Opaque cursor naming the page *after*
            this one, or ``None`` when this is the last page. A page truncated
            by the paginator's ``limit`` also reports ``None`` here even though
            the server had more — resume from
            :attr:`Paginator.pagination_token` instead.
        usage (Any): What the request for this page cost, for listings whose
            responses report it: a
            :class:`~pinecone.models.documents.responses.DocumentListUsage` on
            ``documents.list`` pages. ``None`` for listings that report no
            per-page usage.
        incompatible (list): Resources on this page that this API version
            cannot describe, left out of ``items``. Empty for listings that
            never carry any.

    Examples:
        >>> pages = pc.backup_schedules.iter_history(
        ...     schedule_id="e88f7273-42aa-47e9-af73-593827136867"
        ... ).pages()
        >>> first = next(pages)
        >>> len(first.items), first.has_more
        (1, True)

    .. seealso::
       `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__
       — walking, limiting, and resuming a listing.
    """

    def __init__(
        self,
        *,
        items: list[T],
        pagination_token: str | None,
        usage: Any = None,
        incompatible: Sequence[IncompatibleResource] = (),
    ) -> None:
        self.items = items
        self.pagination_token = pagination_token or None
        self.usage = usage
        self.incompatible: list[IncompatibleResource] = list(incompatible)

    @property
    def has_more(self) -> bool:
        """Whether a page follows this one, i.e. whether it carries a token."""
        return self.pagination_token is not None

    def __repr__(self) -> str:
        extra = "" if self.usage is None else f", usage={self.usage!r}"
        if self.incompatible:
            extra += f", incompatible={self.incompatible!r}"
        return f"Page(items={self.items!r}, pagination_token={self.pagination_token!r}{extra})"


class Paginator(IncompatibleDisplay, Generic[T]):
    """Lazy cursor over a listing endpoint that returns its results in pages.

    Returned by the SDK's sync list methods; not constructed directly. Nothing
    is requested until you iterate, and each page is fetched only once the
    previous one runs out, so a listing you stop reading early costs only the
    pages you actually consumed.

    Iterate it directly to get items and never think about pages. Use
    :meth:`pages` when the page boundary matters — checkpointing a long walk,
    or handing each response straight to a batch job. Use :meth:`to_list` when
    you want the whole listing in memory at once.

    A paginator is re-iterable, and every walk restarts from the token it was
    built with rather than continuing where the last one stopped.

    Args:
        fetch_page: Called with a pagination token (``None`` for the first
            page) and returns the matching :class:`Page`. Supplied by the list
            method that built this paginator.
        initial_token: Token to resume from, taken from an earlier walk's
            :attr:`pagination_token`; ``None`` starts at the first page.
        limit: Stop after this many items across all pages; ``None`` walks to
            the end of the listing.

    Examples:
        >>> for index in pc.indexes.list():
        ...     print(index.name, index.status.state)

    .. seealso::
       `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__
       — the same mechanics with async examples, plus
       the separate ``list_paginated`` interface for vector IDs.
    """

    def __init__(
        self,
        *,
        fetch_page: Callable[[str | None], Page[T]],
        initial_token: str | None = None,
        limit: int | None = None,
    ) -> None:
        self._fetch_page = fetch_page
        self._initial_token = initial_token
        self._limit = limit
        self._pagination_token: str | None = initial_token
        self._fetched = False
        self._incompatible: list[IncompatibleResource] = []

    @property
    def pagination_token(self) -> str | None:
        """Cursor for the page after the one most recently fetched.

        Persist this to resume the walk in a later process — pass it back as
        the list method's ``pagination_token``. It reflects only what has been
        fetched so far: before you iterate it is whatever token the paginator
        was built with, and it is ``None`` once the walk reaches the last page.
        A paginator built without ``initial_token`` therefore also reports
        ``None`` before the first fetch, which does not mean the listing is
        empty; the repr shows ``has_more=None`` until a page has been fetched.
        """
        return self._pagination_token

    @property
    def incompatible(self) -> list[IncompatibleResource]:
        """Resources this API version cannot describe, from the pages fetched so far.

        Iteration leaves them out. The list fills in as pages are fetched and
        starts over with each new walk, so read it after iterating. Empty, never
        ``None``, before the first page and for listings that never carry any.

        Examples:
            >>> indexes = pc.indexes.list()
            >>> names = [index.name for index in indexes]
            >>> [entry.resource_id for entry in indexes.incompatible]
            ['docs-v2']
        """
        return self._incompatible

    def __iter__(self) -> Generator[T, None, None]:
        count = 0
        token: str | None = self._initial_token
        self._incompatible = []
        while True:
            page = self._fetch_page(token)
            self._pagination_token = page.pagination_token or None
            self._fetched = True
            self._incompatible.extend(page.incompatible)
            for item in page.items:
                if self._limit is not None and count >= self._limit:
                    return
                yield item
                count += 1
            if self._limit is not None and count >= self._limit:
                return
            if not page.pagination_token:
                return
            token = page.pagination_token

    def pages(self) -> Generator[Page[T], None, None]:
        """Walk the listing one :class:`Page` at a time instead of item by item.

        When ``limit`` is set, yields whole pages until the remaining budget is
        smaller than the next page, then yields that page truncated and stops.
        The truncated page reports ``pagination_token=None``; to carry on
        later, resume from this paginator's own :attr:`pagination_token`, which
        still holds the server's cursor.

        Returns:
            :class:`~collections.abc.Generator` of :class:`Page`, each with an
            ``items`` list and a ``pagination_token`` naming the page after it.

        Examples:
            >>> runs = pc.backup_schedules.iter_history(
            ...     schedule_id="e88f7273-42aa-47e9-af73-593827136867"
            ... )
            >>> [(len(page.items), page.has_more) for page in runs.pages()]
            [(1, True), (1, False)]
        """
        count = 0
        token: str | None = self._initial_token
        self._incompatible = []
        while True:
            page = self._fetch_page(token)
            self._pagination_token = page.pagination_token or None
            self._fetched = True
            self._incompatible.extend(page.incompatible)
            if self._limit is not None:
                remaining = self._limit - count
                if remaining <= 0:
                    return
                if len(page.items) > remaining:
                    yield Page(
                        items=page.items[:remaining],
                        pagination_token=None,
                        usage=page.usage,
                        incompatible=page.incompatible,
                    )
                    return
                count += len(page.items)
            yield page
            if self._limit is not None and count >= self._limit:
                return
            if not page.pagination_token:
                return
            token = page.pagination_token

    def to_list(self) -> list[T]:
        """Walk every remaining page and return all the items in one list.

        Every page is fetched before this returns and the whole listing is
        held in memory, so iterate the paginator instead when the listing is
        large or you may stop early.

        Returns:
            list of every item the walk produced, in server order.

        Examples:
            >>> runs = pc.backup_schedules.iter_history(
            ...     schedule_id="e88f7273-42aa-47e9-af73-593827136867"
            ... )
            >>> len(runs.to_list())
            2
        """
        return list(self)

    def __repr__(self) -> str:
        has_more = (
            None
            if not self._fetched and self._pagination_token is None
            else (self._pagination_token is not None)
        )
        parts = [f"has_more={has_more!r}"]
        if self._limit is not None:
            parts.append(f"limit={self._limit!r}")
        return f"Paginator({', '.join(parts)}{incompatible_suffix(self._incompatible)})"

    def _items_count(self) -> int | None:
        return None

    _repr_pretty_ = IncompatibleDisplay._repr_pretty_


class AsyncPaginator(IncompatibleDisplay, Generic[T]):
    """Lazy cursor over a paged listing, for use with ``async for``.

    What :class:`Paginator` is on :class:`~pinecone.Pinecone`, this is on
    :class:`~pinecone.AsyncPinecone`: returned by the async list methods, never
    constructed directly. The list method itself is not a coroutine — it hands
    back the paginator synchronously, and the awaiting happens as you walk it.

    Args:
        fetch_page: Awaitable called with a pagination token (``None`` for the
            first page), returning the matching :class:`Page`. Supplied by the
            list method that built this paginator.
        initial_token: Token to resume from, taken from an earlier walk's
            :attr:`pagination_token`; ``None`` starts at the first page.
        limit: Stop after this many items across all pages; ``None`` walks to
            the end of the listing.

    Examples:
        .. code-block:: python

            from pinecone import AsyncPinecone

            async with AsyncPinecone(api_key="your-api-key") as pc:
                async for index in pc.indexes.list():
                    print(index.name, index.status.state)

    .. seealso::
       `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__
       — walking, limiting, and resuming a listing.
    """

    def __init__(
        self,
        *,
        fetch_page: Callable[[str | None], Awaitable[Page[T]]],
        initial_token: str | None = None,
        limit: int | None = None,
    ) -> None:
        self._fetch_page = fetch_page
        self._initial_token = initial_token
        self._limit = limit
        self._pagination_token: str | None = initial_token
        self._fetched = False
        self._incompatible: list[IncompatibleResource] = []

    @property
    def pagination_token(self) -> str | None:
        """Cursor for the page after the one most recently fetched.

        Persist this to resume the walk in a later process — pass it back as
        the list method's ``pagination_token``. It reflects only what has been
        fetched so far: before you iterate it is whatever token the paginator
        was built with, and it is ``None`` once the walk reaches the last page.
        A paginator built without ``initial_token`` therefore also reports
        ``None`` before the first fetch, which does not mean the listing is
        empty; the repr shows ``has_more=None`` until a page has been fetched.
        """
        return self._pagination_token

    @property
    def incompatible(self) -> list[IncompatibleResource]:
        """Resources this API version cannot describe, from the pages fetched so far.

        Iteration leaves them out. The list fills in as pages are fetched and
        starts over with each new walk, so read it after iterating. Empty, never
        ``None``, before the first page and for listings that never carry any.

        Examples:
            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    indexes = pc.indexes.list()
                    names = [index.name async for index in indexes]
                    skipped = [entry.resource_id for entry in indexes.incompatible]
        """
        return self._incompatible

    async def __aiter__(self) -> AsyncGenerator[T, None]:
        count = 0
        token: str | None = self._initial_token
        self._incompatible = []
        while True:
            page = await self._fetch_page(token)
            self._pagination_token = page.pagination_token or None
            self._fetched = True
            self._incompatible.extend(page.incompatible)
            for item in page.items:
                if self._limit is not None and count >= self._limit:
                    return
                yield item
                count += 1
            if self._limit is not None and count >= self._limit:
                return
            if not page.pagination_token:
                return
            token = page.pagination_token

    async def pages(self) -> AsyncGenerator[Page[T], None]:
        """Walk the listing one :class:`Page` at a time instead of item by item.

        When ``limit`` is set, yields whole pages until the remaining budget is
        smaller than the next page, then yields that page truncated and stops.
        The truncated page reports ``pagination_token=None``; to carry on
        later, resume from this paginator's own :attr:`pagination_token`, which
        still holds the server's cursor.

        Returns:
            :class:`~collections.abc.AsyncGenerator` of :class:`Page`, each
            with an ``items`` list and a ``pagination_token`` naming the page
            after it.

        Examples:
            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    async for page in pc.indexes.list().pages():
                        print(len(page.items), page.has_more)
        """
        count = 0
        token: str | None = self._initial_token
        self._incompatible = []
        while True:
            page = await self._fetch_page(token)
            self._pagination_token = page.pagination_token or None
            self._fetched = True
            self._incompatible.extend(page.incompatible)
            if self._limit is not None:
                remaining = self._limit - count
                if remaining <= 0:
                    return
                if len(page.items) > remaining:
                    yield Page(
                        items=page.items[:remaining],
                        pagination_token=None,
                        usage=page.usage,
                        incompatible=page.incompatible,
                    )
                    return
                count += len(page.items)
            yield page
            if self._limit is not None and count >= self._limit:
                return
            if not page.pagination_token:
                return
            token = page.pagination_token

    async def to_list(self) -> list[T]:
        """Walk every remaining page and return all the items in one list.

        Every page is fetched before this returns and the whole listing is
        held in memory, so iterate the paginator instead when the listing is
        large or you may stop early.

        Returns:
            list of every item the walk produced, in server order.

        Examples:
            .. code-block:: python

                async with AsyncPinecone(api_key="your-api-key") as pc:
                    indexes = await pc.indexes.list().to_list()
        """
        return [item async for item in self]

    def __repr__(self) -> str:
        has_more = (
            None
            if not self._fetched and self._pagination_token is None
            else (self._pagination_token is not None)
        )
        parts = [f"has_more={has_more!r}"]
        if self._limit is not None:
            parts.append(f"limit={self._limit!r}")
        return f"AsyncPaginator({', '.join(parts)}{incompatible_suffix(self._incompatible)})"

    def _items_count(self) -> int | None:
        return None

    _repr_pretty_ = IncompatibleDisplay._repr_pretty_
