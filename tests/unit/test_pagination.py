"""Unit tests for Page, Paginator, and AsyncPaginator."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from pinecone.models.pagination import AsyncPaginator, Page, Paginator

# ---------------------------------------------------------------------------
# Page tests
# ---------------------------------------------------------------------------


def test_page_has_more_with_token() -> None:
    page: Page[int] = Page(items=[1], pagination_token="tok")
    assert page.has_more is True


def test_page_has_more_without_token() -> None:
    page: Page[int] = Page(items=[1], pagination_token=None)
    assert page.has_more is False


def test_page_repr() -> None:
    page: Page[int] = Page(items=[1, 2], pagination_token="tok")
    r = repr(page)
    assert "items" in r
    assert "pagination_token" in r
    assert "[1, 2]" in r
    assert "'tok'" in r


# ---------------------------------------------------------------------------
# Paginator (sync) tests
# ---------------------------------------------------------------------------


def test_paginator_single_page() -> None:
    """Single page with no token yields all items."""
    fetch = MagicMock(return_value=Page(items=[1, 2, 3], pagination_token=None))
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    assert list(pag) == [1, 2, 3]
    fetch.assert_called_once_with(None)


def test_paginator_multi_page() -> None:
    """Two pages yield items from both."""
    fetch = MagicMock(
        side_effect=[
            Page(items=[1, 2], pagination_token="p2"),
            Page(items=[3, 4], pagination_token=None),
        ]
    )
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    assert list(pag) == [1, 2, 3, 4]


def test_paginator_with_limit() -> None:
    """5 items across 2 pages, limit=3 yields 3 items."""
    fetch = MagicMock(
        side_effect=[
            Page(items=[1, 2, 3], pagination_token="p2"),
            Page(items=[4, 5], pagination_token=None),
        ]
    )
    pag: Paginator[int] = Paginator(fetch_page=fetch, limit=3)
    assert list(pag) == [1, 2, 3]


@pytest.mark.parametrize("by_page", [False, True])
def test_paginator_limit_zero(by_page: bool) -> None:
    fetch = MagicMock(return_value=Page(items=[1, 2], pagination_token="p3"))
    pag: Paginator[int] = Paginator(fetch_page=fetch, initial_token="p2", limit=0)

    assert list(pag.pages() if by_page else pag) == []
    assert pag.pagination_token == "p2"
    fetch.assert_not_called()


def test_paginator_empty_first_page() -> None:
    """First page empty with no token yields nothing."""
    fetch = MagicMock(return_value=Page(items=[], pagination_token=None))
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    assert list(pag) == []


def test_paginator_pages_method() -> None:
    """.pages() yields Page objects."""
    p1: Page[int] = Page(items=[1, 2], pagination_token="p2")
    p2: Page[int] = Page(items=[3], pagination_token=None)
    fetch = MagicMock(side_effect=[p1, p2])
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    pages = list(pag.pages())
    assert pages == [p1, p2]
    assert all(isinstance(p, Page) for p in pages)


def test_paginator_to_list() -> None:
    """.to_list() returns a list of all items."""
    fetch = MagicMock(
        side_effect=[
            Page(items=[1, 2], pagination_token="p2"),
            Page(items=[3], pagination_token=None),
        ]
    )
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    assert pag.to_list() == [1, 2, 3]


def test_paginator_pagination_token_updated() -> None:
    """After full iteration, .pagination_token is None."""
    fetch = MagicMock(
        side_effect=[
            Page(items=[1], pagination_token="p2"),
            Page(items=[2], pagination_token=None),
        ]
    )
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    list(pag)
    assert pag.pagination_token is None


def test_paginator_repr() -> None:
    fetch = MagicMock(return_value=Page(items=[], pagination_token=None))
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    list(pag)
    assert repr(pag) == "Paginator(has_more=False)"


def test_paginator_pages_with_limit() -> None:
    """3 pages of 3 items each, limit=5 → first page full, second truncated to 2, third never fetched."""
    fetch = MagicMock(
        side_effect=[
            Page(items=[1, 2, 3], pagination_token="p2"),
            Page(items=[4, 5, 6], pagination_token="p3"),
            Page(items=[7, 8, 9], pagination_token=None),
        ]
    )
    pag: Paginator[int] = Paginator(fetch_page=fetch, limit=5)
    result = list(pag.pages())
    assert len(result) == 2
    assert result[0].items == [1, 2, 3]
    assert result[1].items == [4, 5]
    assert fetch.call_count == 2


def test_paginator_pages_without_limit() -> None:
    """Without limit, all pages are yielded in full."""
    fetch = MagicMock(
        side_effect=[
            Page(items=[1, 2], pagination_token="p2"),
            Page(items=[3, 4], pagination_token="p3"),
            Page(items=[5], pagination_token=None),
        ]
    )
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    result = list(pag.pages())
    assert len(result) == 3
    assert result[0].items == [1, 2]
    assert result[1].items == [3, 4]
    assert result[2].items == [5]


def test_paginator_pages_limit_exact_boundary() -> None:
    """limit equals total items → all pages yielded without truncation."""
    fetch = MagicMock(
        side_effect=[
            Page(items=[1, 2, 3], pagination_token="p2"),
            Page(items=[4, 5, 6], pagination_token=None),
        ]
    )
    pag: Paginator[int] = Paginator(fetch_page=fetch, limit=6)
    result = list(pag.pages())
    assert len(result) == 2
    assert result[0].items == [1, 2, 3]
    assert result[1].items == [4, 5, 6]


# ---------------------------------------------------------------------------
# AsyncPaginator tests
# ---------------------------------------------------------------------------


async def test_async_paginator_single_page() -> None:
    """Single page with no token yields all items."""
    fetch = AsyncMock(return_value=Page(items=[1, 2, 3], pagination_token=None))
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    result = [item async for item in pag]
    assert result == [1, 2, 3]
    fetch.assert_called_once_with(None)


async def test_async_paginator_multi_page() -> None:
    """Two pages yield items from both."""
    fetch = AsyncMock(
        side_effect=[
            Page(items=[1, 2], pagination_token="p2"),
            Page(items=[3, 4], pagination_token=None),
        ]
    )
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    result = [item async for item in pag]
    assert result == [1, 2, 3, 4]


@pytest.mark.parametrize("by_page", [False, True])
async def test_async_paginator_limit_zero(by_page: bool) -> None:
    fetch = AsyncMock(return_value=Page(items=[1, 2], pagination_token="p3"))
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, initial_token="p2", limit=0)

    assert [item async for item in (pag.pages() if by_page else pag)] == []
    assert pag.pagination_token == "p2"
    fetch.assert_not_awaited()


async def test_async_paginator_with_limit() -> None:
    """5 items across 2 pages, limit=3 yields 3 items."""
    fetch = AsyncMock(
        side_effect=[
            Page(items=[1, 2, 3], pagination_token="p2"),
            Page(items=[4, 5], pagination_token=None),
        ]
    )
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, limit=3)
    result = [item async for item in pag]
    assert result == [1, 2, 3]


async def test_async_paginator_pages_method() -> None:
    """.pages() yields Page objects."""
    p1: Page[int] = Page(items=[1, 2], pagination_token="p2")
    p2: Page[int] = Page(items=[3], pagination_token=None)
    fetch = AsyncMock(side_effect=[p1, p2])
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    pages = [p async for p in pag.pages()]
    assert pages == [p1, p2]
    assert all(isinstance(p, Page) for p in pages)


async def test_async_paginator_to_list() -> None:
    """.to_list() returns a list of all items."""
    fetch = AsyncMock(
        side_effect=[
            Page(items=[1, 2], pagination_token="p2"),
            Page(items=[3], pagination_token=None),
        ]
    )
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    result = await pag.to_list()
    assert result == [1, 2, 3]


async def test_async_paginator_repr() -> None:
    fetch = AsyncMock(return_value=Page(items=[], pagination_token=None))
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    await pag.to_list()
    assert repr(pag) == "AsyncPaginator(has_more=False)"


async def test_async_paginator_pages_with_limit() -> None:
    """3 pages of 3 items each, limit=5 → first page full, second truncated to 2, third never fetched."""
    fetch = AsyncMock(
        side_effect=[
            Page(items=[1, 2, 3], pagination_token="p2"),
            Page(items=[4, 5, 6], pagination_token="p3"),
            Page(items=[7, 8, 9], pagination_token=None),
        ]
    )
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, limit=5)
    result = [p async for p in pag.pages()]
    assert len(result) == 2
    assert result[0].items == [1, 2, 3]
    assert result[1].items == [4, 5]
    assert fetch.call_count == 2


# ---------------------------------------------------------------------------
# Repr tests
# ---------------------------------------------------------------------------


def test_paginator_repr_shows_has_more() -> None:
    """has_more=True when initial token is set."""
    fetch = MagicMock(return_value=Page(items=[], pagination_token=None))
    pag: Paginator[int] = Paginator(fetch_page=fetch, initial_token="some-token")
    assert "has_more=True" in repr(pag)


def test_paginator_repr_shows_limit() -> None:
    """limit shown when set."""
    fetch = MagicMock(return_value=Page(items=[], pagination_token=None))
    pag: Paginator[int] = Paginator(fetch_page=fetch, limit=100)
    list(pag)
    r = repr(pag)
    assert "limit=100" in r
    assert "has_more=False" in r


def test_paginator_repr_no_limit_omits_limit() -> None:
    """limit not shown when not set."""
    fetch = MagicMock(return_value=Page(items=[], pagination_token=None))
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    assert "limit" not in repr(pag)


def test_async_paginator_repr_shows_has_more() -> None:
    """has_more=True when initial token is set."""
    fetch = AsyncMock(return_value=Page(items=[], pagination_token=None))
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, initial_token="some-token")
    assert "has_more=True" in repr(pag)


async def test_async_paginator_repr_shows_limit() -> None:
    """limit shown when set."""
    fetch = AsyncMock(return_value=Page(items=[], pagination_token=None))
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, limit=100)
    await pag.to_list()
    r = repr(pag)
    assert "limit=100" in r
    assert "has_more=False" in r


def _two_pages() -> list[Page[int]]:
    return [
        Page(items=[1], pagination_token="p2"),
        Page(items=[2], pagination_token=None),
    ]


def test_paginator_repr_before_first_fetch_does_not_claim_exhausted() -> None:
    fetch = MagicMock(side_effect=_two_pages())
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    assert repr(pag) == "Paginator(has_more=None)"
    assert len(fetch.call_args_list) == 0


def test_paginator_repr_across_walk() -> None:
    fetch = MagicMock(side_effect=_two_pages())
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    it = iter(pag)
    next(it)
    assert repr(pag) == "Paginator(has_more=True)"
    list(it)
    assert repr(pag) == "Paginator(has_more=False)"


def test_paginator_repr_after_pages_walk() -> None:
    fetch = MagicMock(side_effect=_two_pages())
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    next(iter(pag.pages()))
    assert repr(pag) == "Paginator(has_more=True)"


def test_paginator_repr_empty_listing_after_fetch_is_exhausted() -> None:
    fetch = MagicMock(return_value=Page(items=[], pagination_token=None))
    pag: Paginator[int] = Paginator(fetch_page=fetch)
    assert repr(pag) == "Paginator(has_more=None)"
    list(pag)
    assert repr(pag) == "Paginator(has_more=False)"


def test_paginator_repr_before_first_fetch_keeps_limit() -> None:
    fetch = MagicMock(side_effect=_two_pages())
    pag: Paginator[int] = Paginator(fetch_page=fetch, limit=5)
    assert repr(pag) == "Paginator(has_more=None, limit=5)"


async def test_async_paginator_repr_before_first_fetch_does_not_claim_exhausted() -> None:
    fetch = AsyncMock(side_effect=_two_pages())
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    assert repr(pag) == "AsyncPaginator(has_more=None)"
    assert len(fetch.call_args_list) == 0


async def test_async_paginator_repr_across_walk() -> None:
    fetch = AsyncMock(side_effect=_two_pages())
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    it = pag.__aiter__()
    await it.__anext__()
    assert repr(pag) == "AsyncPaginator(has_more=True)"
    async for _ in it:
        pass
    assert repr(pag) == "AsyncPaginator(has_more=False)"


async def test_async_paginator_repr_after_pages_walk() -> None:
    fetch = AsyncMock(side_effect=_two_pages())
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch)
    await pag.pages().__anext__()
    assert repr(pag) == "AsyncPaginator(has_more=True)"


async def test_async_paginator_repr_before_first_fetch_keeps_limit() -> None:
    fetch = AsyncMock(side_effect=_two_pages())
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, limit=5)
    assert repr(pag) == "AsyncPaginator(has_more=None, limit=5)"


# ---------------------------------------------------------------------------
# A limit that ends exactly at a page boundary
# ---------------------------------------------------------------------------


def _boundary_pages() -> list[Page[int]]:
    return [
        Page(items=[1, 2], pagination_token="p2"),
        Page(items=[3, 4], pagination_token="p3"),
        Page(items=[5], pagination_token=None),
    ]


def test_paginator_limit_at_page_end_does_not_fetch_ahead() -> None:
    fetch = MagicMock(side_effect=_boundary_pages())
    pag: Paginator[int] = Paginator(fetch_page=fetch, limit=2)

    assert list(pag) == [1, 2]
    assert fetch.call_count == 1
    assert pag.pagination_token == "p2"
    resumed: Paginator[int] = Paginator(
        fetch_page=MagicMock(side_effect=_boundary_pages()[1:]), initial_token=pag.pagination_token
    )
    assert list(resumed) == [3, 4, 5]


def test_paginator_pages_limit_at_page_end_does_not_fetch_ahead() -> None:
    fetch = MagicMock(side_effect=_boundary_pages())
    pag: Paginator[int] = Paginator(fetch_page=fetch, limit=4)

    assert [page.items for page in pag.pages()] == [[1, 2], [3, 4]]
    assert fetch.call_count == 2
    assert pag.pagination_token == "p3"


async def test_async_paginator_limit_at_page_end_does_not_fetch_ahead() -> None:
    fetch = AsyncMock(side_effect=_boundary_pages())
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, limit=2)

    assert [item async for item in pag] == [1, 2]
    assert fetch.await_count == 1
    assert pag.pagination_token == "p2"


async def test_async_paginator_pages_limit_at_page_end_does_not_fetch_ahead() -> None:
    fetch = AsyncMock(side_effect=_boundary_pages())
    pag: AsyncPaginator[int] = AsyncPaginator(fetch_page=fetch, limit=4)

    assert [page.items async for page in pag.pages()] == [[1, 2], [3, 4]]
    assert fetch.await_count == 2
    assert pag.pagination_token == "p3"
