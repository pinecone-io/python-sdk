"""The ``index.namespaces`` resource and the deprecated flat namespace methods.

``Index``, ``AsyncIndex`` and ``GrpcIndex`` each expose a ``namespaces`` resource
(``create``/``describe``/``delete``/``list``/``list_paginated``) that owns the one
wire implementation. The flat methods (``create_namespace`` and the rest) are
deprecated aliases that forward to it. These tests pin both halves: the resource
sends the right request, and each alias forwards the same arguments, returns the
resource's result, sends a byte-identical request, keeps its old call shape, and
emits no warning.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import orjson
import pytest
import respx

from pinecone import AsyncIndex, Index
from pinecone.async_client.namespaces import AsyncNamespaces
from pinecone.client.namespaces import Namespaces
from pinecone.errors.exceptions import PineconeValueError, ValidationError
from pinecone.grpc import GrpcIndex
from pinecone.grpc.namespaces import GrpcNamespaces
from pinecone.models.namespaces.models import ListNamespacesResponse, NamespaceDescription

INDEX_HOST = "movies-abc123.svc.pinecone.io"
NS_URL = f"https://{INDEX_HOST}/namespaces"

FLAT_TO_RESOURCE = {
    "create_namespace": "create",
    "describe_namespace": "describe",
    "delete_namespace": "delete",
    "list_namespaces_paginated": "list_paginated",
    "list_namespaces": "list",
}

# The flat methods' signatures as 10.x shipped them; the aliases must keep these.
FLAT_SIGNATURES = {
    "create_namespace": "(self, *, name: 'str', schema: 'dict[str, Any] | None' = None, "
    "timeout: 'float | None' = None) -> 'NamespaceDescription'",
    "describe_namespace": "(self, *, name: 'str | None' = None, timeout: 'float | None' = None, "
    "**kwargs: 'str') -> 'NamespaceDescription'",
    "delete_namespace": "(self, *, name: 'str | None' = None, timeout: 'float | None' = None, "
    "**kwargs: 'str') -> 'None'",
    "list_namespaces_paginated": "(self, *, prefix: 'str | None' = None, "
    "limit: 'int | None' = None, pagination_token: 'str | None' = None, "
    "timeout: 'float | None' = None) -> 'ListNamespacesResponse'",
}

# One call per flat method: (flat kwargs, kwargs the resource method must receive).
FORWARDED_CALLS: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    (
        "create_namespace",
        {"name": "movies-en", "schema": {"fields": {"genre": {"filterable": True}}}, "timeout": 5},
        {"name": "movies-en", "schema": {"fields": {"genre": {"filterable": True}}}, "timeout": 5},
    ),
    (
        "create_namespace",
        {"name": "movies-en"},
        {"name": "movies-en", "schema": None, "timeout": None},
    ),
    (
        "describe_namespace",
        {"name": "movies-en", "timeout": 3},
        {"name": "movies-en", "timeout": 3},
    ),
    ("describe_namespace", {"namespace": "movies-en"}, {"name": "movies-en", "timeout": None}),
    ("delete_namespace", {"name": "movies-en", "timeout": 3}, {"name": "movies-en", "timeout": 3}),
    ("delete_namespace", {"namespace": "movies-en"}, {"name": "movies-en", "timeout": None}),
    (
        "list_namespaces_paginated",
        {"prefix": "movies-", "limit": 10, "pagination_token": "tok", "timeout": 2},
        {"prefix": "movies-", "limit": 10, "pagination_token": "tok", "timeout": 2},
    ),
    (
        "list_namespaces_paginated",
        {},
        {"prefix": None, "limit": None, "pagination_token": None, "timeout": None},
    ),
    (
        "list_namespaces",
        {"prefix": "movies-", "limit": 10, "timeout": 2},
        {"prefix": "movies-", "limit": 10, "timeout": 2},
    ),
    ("list_namespaces", {}, {"prefix": None, "limit": None, "timeout": None}),
]


def _ids(calls: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> list[str]:
    return [f"{flat}-{'-'.join(sorted(kwargs)) or 'defaults'}" for flat, kwargs, _ in calls]


def _sync_index() -> Index:
    return Index(host=INDEX_HOST, api_key="test-key")


def _async_index() -> AsyncIndex:
    return AsyncIndex(host=INDEX_HOST, api_key="test-key")


def _grpc_channel() -> MagicMock:
    channel = MagicMock()
    channel.create_namespace.return_value = {"name": "movies-en", "record_count": 0}
    channel.describe_namespace.return_value = {"name": "movies-en", "record_count": 7}
    channel.delete_namespace.return_value = None
    channel.list_namespaces.return_value = {
        "namespaces": [{"name": "movies-en", "record_count": 7}],
        "total_count": 1,
    }
    return channel


def _grpc_index(channel: MagicMock) -> GrpcIndex:
    module = MagicMock()
    module.GrpcChannel.return_value = channel
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        return GrpcIndex(host=INDEX_HOST, api_key="test-key")


def _ns(name: str = "movies-en", count: int = 0) -> dict[str, Any]:
    return {"name": name, "record_count": count}


# ---------------------------------------------------------------------------
# The resource property
# ---------------------------------------------------------------------------


class TestResourceProperty:
    def test_sync_index_exposes_a_cached_namespaces_resource(self) -> None:
        idx = _sync_index()
        assert isinstance(idx.namespaces, Namespaces)
        assert idx.namespaces is idx.namespaces

    def test_async_index_exposes_a_cached_namespaces_resource(self) -> None:
        idx = _async_index()
        assert isinstance(idx.namespaces, AsyncNamespaces)
        assert idx.namespaces is idx.namespaces

    def test_grpc_index_exposes_a_cached_namespaces_resource(self) -> None:
        idx = _grpc_index(_grpc_channel())
        assert isinstance(idx.namespaces, GrpcNamespaces)
        assert idx.namespaces is idx.namespaces

    @pytest.mark.parametrize("cls", [Namespaces, AsyncNamespaces, GrpcNamespaces])
    def test_resource_has_every_namespace_operation(self, cls: type) -> None:
        for name in FLAT_TO_RESOURCE.values():
            assert callable(getattr(cls, name)), name

    def test_reprs(self) -> None:
        assert repr(_sync_index().namespaces) == "Namespaces()"
        assert repr(_async_index().namespaces) == "AsyncNamespaces()"
        assert repr(_grpc_index(_grpc_channel()).namespaces) == "GrpcNamespaces()"


# ---------------------------------------------------------------------------
# Resource methods on the wire
# ---------------------------------------------------------------------------


class TestSyncResource:
    @respx.mock
    def test_create_posts_name_and_schema(self) -> None:
        route = respx.post(NS_URL).mock(return_value=httpx.Response(200, json=_ns()))
        result = _sync_index().namespaces.create(
            name="movies-en", schema={"fields": {"genre": {"filterable": True}}}
        )
        assert isinstance(result, NamespaceDescription)
        assert result.name == "movies-en"
        assert orjson.loads(route.calls.last.request.content) == {
            "name": "movies-en",
            "schema": {"fields": {"genre": {"filterable": True}}},
        }

    @respx.mock
    def test_describe_percent_encodes_the_name(self) -> None:
        route = respx.get(f"{NS_URL}/movies%2Fen").mock(
            return_value=httpx.Response(200, json=_ns("movies/en", 7))
        )
        result = _sync_index().namespaces.describe(name="movies/en")
        assert route.called
        assert result.record_count == 7

    @respx.mock
    def test_delete_sends_delete(self) -> None:
        route = respx.delete(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(202))
        assert _sync_index().namespaces.delete(name="movies-en") is None  # type: ignore[func-returns-value]
        assert route.called

    @respx.mock
    def test_list_paginated_sends_query_params(self) -> None:
        route = respx.get(NS_URL).mock(
            return_value=httpx.Response(
                200, json={"namespaces": [_ns()], "pagination": {"next": "t2"}, "total_count": 3}
            )
        )
        page = _sync_index().namespaces.list_paginated(
            prefix="movies-", limit=1, pagination_token="t1"
        )
        assert isinstance(page, ListNamespacesResponse)
        assert page.pagination is not None and page.pagination.next == "t2"
        params = route.calls.last.request.url.params
        assert dict(params) == {"prefix": "movies-", "limit": "1", "paginationToken": "t1"}

    @respx.mock
    def test_list_follows_tokens_and_skips_empty_pages(self) -> None:
        respx.get(NS_URL).mock(
            side_effect=[
                httpx.Response(200, json={"namespaces": [_ns("a")], "pagination": {"next": "t"}}),
                httpx.Response(200, json={"namespaces": []}),
            ]
        )
        pages = list(_sync_index().namespaces.list())
        assert [ns.name for p in pages for ns in p.namespaces] == ["a"]

    def test_list_validates_on_first_iteration(self) -> None:
        pages = _sync_index().namespaces.list(limit=0)
        with pytest.raises(PineconeValueError):
            next(pages)

    def test_reserved_name_is_refused_before_sending(self) -> None:
        with pytest.raises(PineconeValueError):
            _sync_index().namespaces.create(name="__default__")

    def test_positional_arguments_are_refused(self) -> None:
        with pytest.raises(PineconeValueError, match="keyword-only"):
            _sync_index().namespaces.describe("movies-en")  # type: ignore[call-arg]


class TestAsyncResource:
    @respx.mock
    async def test_create_posts_name_and_schema(self) -> None:
        route = respx.post(NS_URL).mock(return_value=httpx.Response(200, json=_ns()))
        result = await _async_index().namespaces.create(
            name="movies-en", schema={"fields": {"genre": {"filterable": True}}}
        )
        assert result.name == "movies-en"
        assert orjson.loads(route.calls.last.request.content)["schema"] == {
            "fields": {"genre": {"filterable": True}}
        }

    @respx.mock
    async def test_describe_and_delete(self) -> None:
        respx.get(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(200, json=_ns(count=4)))
        deleted = respx.delete(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(202))
        idx = _async_index()
        assert (await idx.namespaces.describe(name="movies-en")).record_count == 4
        assert await idx.namespaces.delete(name="movies-en") is None  # type: ignore[func-returns-value]
        assert deleted.called

    @respx.mock
    async def test_list_and_list_paginated(self) -> None:
        respx.get(NS_URL).mock(
            side_effect=[
                httpx.Response(200, json={"namespaces": [_ns("a")], "pagination": {"next": "t"}}),
                httpx.Response(200, json={"namespaces": [_ns("b")]}),
                httpx.Response(200, json={"namespaces": [_ns("c")], "total_count": 1}),
            ]
        )
        idx = _async_index()
        names = [ns.name async for p in idx.namespaces.list() for ns in p.namespaces]
        assert names == ["a", "b"]
        page = await idx.namespaces.list_paginated(prefix="c")
        assert page.total_count == 1

    async def test_positional_arguments_are_refused(self) -> None:
        with pytest.raises(PineconeValueError, match="keyword-only"):
            await _async_index().namespaces.describe("movies-en")  # type: ignore[call-arg]


class TestGrpcResource:
    def test_create_describe_delete_call_the_channel(self) -> None:
        channel = _grpc_channel()
        ns = _grpc_index(channel).namespaces
        assert ns.create(name="movies-en", timeout=4).name == "movies-en"
        channel.create_namespace.assert_called_once_with("movies-en", None, timeout_s=4)
        assert ns.describe(name="movies-en").record_count == 7
        channel.describe_namespace.assert_called_once_with("movies-en", timeout_s=None)
        assert ns.delete(name="movies-en") is None  # type: ignore[func-returns-value]
        channel.delete_namespace.assert_called_once_with("movies-en", timeout_s=None)

    def test_list_paginated_and_list(self) -> None:
        channel = _grpc_channel()
        ns = _grpc_index(channel).namespaces
        page = ns.list_paginated(prefix="movies-", limit=5, pagination_token="t")
        assert page.total_count == 1
        channel.list_namespaces.assert_called_once_with(
            prefix="movies-", limit=5, pagination_token="t", timeout_s=None
        )
        assert [n.name for p in ns.list() for n in p.namespaces] == ["movies-en"]

    def test_positional_arguments_are_refused(self) -> None:
        with pytest.raises(PineconeValueError, match="keyword-only"):
            _grpc_index(_grpc_channel()).namespaces.describe("movies-en")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Flat aliases forward to the resource
# ---------------------------------------------------------------------------


def _sentinel_list() -> Iterator[ListNamespacesResponse]:
    yield ListNamespacesResponse(namespaces=[NamespaceDescription(name="x")])


class TestSyncAliasesForward:
    @pytest.mark.parametrize(
        ("flat", "kwargs", "expected"), FORWARDED_CALLS, ids=_ids(FORWARDED_CALLS)
    )
    @pytest.mark.parametrize(
        "make", [_sync_index, lambda: _grpc_index(_grpc_channel())], ids=["rest", "grpc"]
    )
    def test_forwards_arguments_and_returns_the_result(
        self, make: Callable[[], Any], flat: str, kwargs: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        idx = make()
        method = FLAT_TO_RESOURCE[flat]
        sentinel = object()
        if method == "list":
            pages = list(_sentinel_list())
            mock = MagicMock(return_value=iter(pages))
        else:
            mock = MagicMock(return_value=sentinel)
        with patch.object(idx.namespaces, method, mock):
            result = getattr(idx, flat)(**kwargs)
            if method == "list":
                assert list(result) == pages
            elif method == "delete":
                assert result is None
            else:
                assert result is sentinel
        mock.assert_called_once_with(**expected)


class TestAsyncAliasesForward:
    @pytest.mark.parametrize(
        ("flat", "kwargs", "expected"), FORWARDED_CALLS, ids=_ids(FORWARDED_CALLS)
    )
    async def test_forwards_arguments_and_returns_the_result(
        self, flat: str, kwargs: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        idx = _async_index()
        method = FLAT_TO_RESOURCE[flat]
        sentinel = object()
        if method == "list":
            page = ListNamespacesResponse(namespaces=[NamespaceDescription(name="x")])

            async def pages(**_: Any) -> Any:
                yield page

            mock: Any = MagicMock(side_effect=pages)
        else:
            mock = AsyncMock(return_value=sentinel)
        with patch.object(idx.namespaces, method, mock):
            if method == "list":
                assert [p async for p in getattr(idx, flat)(**kwargs)] == [page]
            else:
                result = await getattr(idx, flat)(**kwargs)
                assert result is (None if method == "delete" else sentinel)
        mock.assert_called_once_with(**expected)


# ---------------------------------------------------------------------------
# Old call shape on the wire: byte-identical to the resource call
# ---------------------------------------------------------------------------


def _requests(route: respx.Route) -> list[tuple[str, str, bytes]]:
    return [(c.request.method, str(c.request.url), c.request.content) for c in route.calls]


class TestWireIdentity:
    @respx.mock
    def test_sync_flat_and_resource_send_identical_requests(self) -> None:
        post = respx.post(NS_URL).mock(return_value=httpx.Response(200, json=_ns()))
        get_one = respx.get(f"{NS_URL}/movies-en").mock(
            return_value=httpx.Response(200, json=_ns())
        )
        delete = respx.delete(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(202))
        listing = respx.get(NS_URL).mock(
            return_value=httpx.Response(200, json={"namespaces": [_ns()]})
        )
        idx = _sync_index()
        schema = {"fields": {"genre": {"filterable": True}}}

        idx.create_namespace(name="movies-en", schema=schema)
        idx.namespaces.create(name="movies-en", schema=schema)
        idx.describe_namespace(namespace="movies-en")
        idx.namespaces.describe(name="movies-en")
        idx.delete_namespace(name="movies-en")
        idx.namespaces.delete(name="movies-en")
        idx.list_namespaces_paginated(prefix="movies-", limit=3, pagination_token="t")
        idx.namespaces.list_paginated(prefix="movies-", limit=3, pagination_token="t")
        list(idx.list_namespaces(prefix="movies-"))
        list(idx.namespaces.list(prefix="movies-"))

        for route in (post, get_one, delete):
            old, new = _requests(route)
            assert old == new
        reqs = _requests(listing)
        assert reqs[0] == reqs[1] and reqs[2] == reqs[3]

    @respx.mock
    async def test_async_flat_and_resource_send_identical_requests(self) -> None:
        post = respx.post(NS_URL).mock(return_value=httpx.Response(200, json=_ns()))
        get_one = respx.get(f"{NS_URL}/movies-en").mock(
            return_value=httpx.Response(200, json=_ns())
        )
        delete = respx.delete(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(202))
        listing = respx.get(NS_URL).mock(
            return_value=httpx.Response(200, json={"namespaces": [_ns()]})
        )
        idx = _async_index()

        await idx.create_namespace(name="movies-en")
        await idx.namespaces.create(name="movies-en")
        await idx.describe_namespace(name="movies-en")
        await idx.namespaces.describe(name="movies-en")
        await idx.delete_namespace(namespace="movies-en")
        await idx.namespaces.delete(name="movies-en")
        await idx.list_namespaces_paginated(limit=3)
        await idx.namespaces.list_paginated(limit=3)
        [p async for p in idx.list_namespaces(prefix="movies-")]
        [p async for p in idx.namespaces.list(prefix="movies-")]

        for route in (post, get_one, delete):
            old, new = _requests(route)
            assert old == new
        reqs = _requests(listing)
        assert reqs[0] == reqs[1] and reqs[2] == reqs[3]

    def test_grpc_flat_and_resource_make_identical_channel_calls(self) -> None:
        channel = _grpc_channel()
        idx = _grpc_index(channel)
        pairs: list[tuple[str, Callable[[], Any], Callable[[], Any]]] = [
            (
                "create_namespace",
                lambda: idx.create_namespace(name="movies-en", timeout=2),
                lambda: idx.namespaces.create(name="movies-en", timeout=2),
            ),
            (
                "describe_namespace",
                lambda: idx.describe_namespace(namespace="movies-en"),
                lambda: idx.namespaces.describe(name="movies-en"),
            ),
            (
                "delete_namespace",
                lambda: idx.delete_namespace(name="movies-en"),
                lambda: idx.namespaces.delete(name="movies-en"),
            ),
            (
                "list_namespaces",
                lambda: idx.list_namespaces_paginated(prefix="m", limit=2, pagination_token="t"),
                lambda: idx.namespaces.list_paginated(prefix="m", limit=2, pagination_token="t"),
            ),
            (
                "list_namespaces",
                lambda: list(idx.list_namespaces(limit=2)),
                lambda: list(idx.namespaces.list(limit=2)),
            ),
        ]
        for rpc, old, new in pairs:
            getattr(channel, rpc).reset_mock()
            old_result, new_result = old(), new()
            assert old_result == new_result
            old_call, new_call = getattr(channel, rpc).call_args_list
            assert old_call == new_call


# ---------------------------------------------------------------------------
# The aliases keep their old shape and behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [Index, AsyncIndex, GrpcIndex])
class TestAliasShape:
    @pytest.mark.parametrize("flat", sorted(FLAT_SIGNATURES))
    def test_signature_is_unchanged(self, cls: type, flat: str) -> None:
        assert str(inspect.signature(getattr(cls, flat))) == FLAT_SIGNATURES[flat]

    def test_list_namespaces_keeps_its_generator_kind(self, cls: type) -> None:
        func = inspect.unwrap(cls.list_namespaces)  # type: ignore[attr-defined]
        if cls is AsyncIndex:
            assert inspect.isasyncgenfunction(func)
        else:
            assert inspect.isgeneratorfunction(func)

    @pytest.mark.parametrize("flat", sorted(FLAT_TO_RESOURCE))
    def test_docstring_marks_it_deprecated(self, cls: type, flat: str) -> None:
        doc = inspect.getdoc(getattr(cls, flat)) or ""
        assert ".. deprecated:: 11.0.0" in doc
        assert f"index.namespaces.{FLAT_TO_RESOURCE[flat]}()" in doc


class TestAliasBehavior:
    @respx.mock
    def test_sync_aliases_emit_no_warning(self) -> None:
        respx.post(NS_URL).mock(return_value=httpx.Response(200, json=_ns()))
        respx.get(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(200, json=_ns()))
        respx.delete(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(202))
        respx.get(NS_URL).mock(return_value=httpx.Response(200, json={"namespaces": [_ns()]}))
        idx = _sync_index()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            idx.create_namespace(name="movies-en")
            idx.describe_namespace(name="movies-en")
            idx.delete_namespace(name="movies-en")
            idx.list_namespaces_paginated()
            list(idx.list_namespaces())

    @respx.mock
    async def test_async_aliases_emit_no_warning(self) -> None:
        respx.post(NS_URL).mock(return_value=httpx.Response(200, json=_ns()))
        respx.get(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(200, json=_ns()))
        respx.delete(f"{NS_URL}/movies-en").mock(return_value=httpx.Response(202))
        respx.get(NS_URL).mock(return_value=httpx.Response(200, json={"namespaces": [_ns()]}))
        idx = _async_index()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            await idx.create_namespace(name="movies-en")
            await idx.describe_namespace(name="movies-en")
            await idx.delete_namespace(name="movies-en")
            await idx.list_namespaces_paginated()
            [p async for p in idx.list_namespaces()]

    @pytest.mark.parametrize("flat", ["describe_namespace", "delete_namespace"])
    @pytest.mark.parametrize(
        "make", [_sync_index, lambda: _grpc_index(_grpc_channel())], ids=["rest", "grpc"]
    )
    def test_name_and_legacy_namespace_together_conflict(
        self, make: Callable[[], Any], flat: str
    ) -> None:
        idx = make()
        with patch.object(idx.namespaces, FLAT_TO_RESOURCE[flat]) as resource:
            with pytest.raises(
                ValidationError, match="Provide either name= or namespace=, not both"
            ):
                getattr(idx, flat)(name="a", namespace="b")
        resource.assert_not_called()

    @pytest.mark.parametrize("flat", ["describe_namespace", "delete_namespace"])
    async def test_async_name_and_legacy_namespace_together_conflict(self, flat: str) -> None:
        idx = _async_index()
        with pytest.raises(ValidationError, match="Provide either name= or namespace=, not both"):
            await getattr(idx, flat)(name="a", namespace="b")

    @pytest.mark.parametrize("flat", ["describe_namespace", "delete_namespace"])
    def test_unknown_keyword_still_raises_type_error(self, flat: str) -> None:
        with pytest.raises(TypeError, match=rf"{flat}\(\) got unexpected keyword arguments"):
            getattr(_sync_index(), flat)(name="a", nmae="b")

    def test_positional_call_still_refused_with_the_keyword_only_message(self) -> None:
        with pytest.raises(
            PineconeValueError, match=r"Index\.create_namespace\(\) is a keyword-only"
        ):
            _sync_index().create_namespace("movies-en")  # type: ignore[call-arg]
