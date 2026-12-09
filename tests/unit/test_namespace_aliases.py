"""Namespace alias operations on the REST lanes, sync and async together.

``Index`` and ``AsyncIndex`` build the same requests through the same adapter, so
these tests hold both to one table: the wire request each method sends (method,
raw path with the alias name percent-encoded, query, body, version header), the
model it returns, the client-side rejections, the error classes the HTTP status
maps to, and the pagination walk. The docstring sections that
``tests/unit/test_async_*_parity.py`` compare byte-for-byte elsewhere are compared
here too, across the gRPC lane as well, since all three clients document the same
contract.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import orjson
import pytest
import respx
from typing_extensions import assert_type

from pinecone._internal.constants import API_VERSION_HEADER, DATA_PLANE_API_VERSION
from pinecone.async_client.async_index import AsyncIndex
from pinecone.async_client.namespace_aliases import AsyncNamespaceAliases
from pinecone.client.namespace_aliases import NamespaceAliases
from pinecone.errors.exceptions import (
    ConflictError,
    ErrorReason,
    FailedPreconditionError,
    NotFoundError,
    PineconeTypeError,
    PineconeValueError,
    ResponseParsingError,
    ServiceError,
)
from pinecone.grpc import GrpcIndex
from pinecone.grpc.namespace_aliases import GrpcNamespaceAliases
from pinecone.index import Index
from pinecone.models.namespaces.models import (
    ListNamespaceAliasesResponse,
    NamespaceAliasDescription,
)

INDEX_HOST = "alias-test-abc123.svc.us-east-1-aws.pinecone.io"
BASE_URL = f"https://{INDEX_HOST}"
ALIASES_URL = f"{BASE_URL}/namespace-aliases"

ALIAS = "films/v1 live"
ENCODED_ALIAS = "films%2Fv1%20live"

CREATED = "2026-09-01T12:00:00Z"
UPDATED = "2026-10-01T09:30:00.123456Z"


def _alias_payload(
    name: str = ALIAS, target: str = "films-2026-09", updated: str = CREATED
) -> dict[str, Any]:
    return {
        "name": name,
        "target_namespace": target,
        "created_at": CREATED,
        "updated_at": updated,
    }


_METHODS = [
    "create",
    "describe",
    "update",
    "delete",
    "list_paginated",
    "list",
]

_WIRE_CASES: list[tuple[str, dict[str, Any], str, str, dict[str, str], Any]] = [
    (
        "create",
        {"name": ALIAS, "target_namespace": "films-2026-09"},
        "POST",
        "/namespace-aliases",
        {},
        {"name": ALIAS, "target_namespace": "films-2026-09"},
    ),
    (
        "describe",
        {"name": ALIAS},
        "GET",
        f"/namespace-aliases/{ENCODED_ALIAS}",
        {},
        None,
    ),
    (
        "update",
        {"name": ALIAS, "target_namespace": "__default__"},
        "PATCH",
        f"/namespace-aliases/{ENCODED_ALIAS}",
        {},
        {"target_namespace": "__default__"},
    ),
    (
        "delete",
        {"name": ALIAS},
        "DELETE",
        f"/namespace-aliases/{ENCODED_ALIAS}",
        {},
        None,
    ),
    (
        "list_paginated",
        {
            "prefix": "films",
            "target_namespace": "films-2026-09",
            "limit": 10,
            "pagination_token": "tok-1",
        },
        "GET",
        "/namespace-aliases",
        {
            "prefix": "films",
            "target_namespace": "films-2026-09",
            "limit": "10",
            "paginationToken": "tok-1",
        },
        None,
    ),
    (
        "list_paginated",
        {},
        "GET",
        "/namespace-aliases",
        {},
        None,
    ),
    *(
        (
            "list_paginated",
            {"limit": limit},
            "GET",
            "/namespace-aliases",
            {"limit": str(limit)},
            None,
        )
        for limit in (0, 101, 2**32 - 1)
    ),
]

_REJECTIONS: list[tuple[str, dict[str, Any], type[Exception], str]] = [
    ("create", {"name": "", "target_namespace": "t"}, PineconeValueError, "name"),
    ("create", {"name": "  ", "target_namespace": "t"}, PineconeValueError, "name"),
    ("create", {"name": 7, "target_namespace": "t"}, PineconeTypeError, "name"),
    (
        "create",
        {"name": "a", "target_namespace": None},
        PineconeTypeError,
        "target_namespace",
    ),
    ("describe", {"name": ""}, PineconeValueError, "name"),
    ("describe", {"name": None}, PineconeTypeError, "name"),
    ("update", {"name": "", "target_namespace": "t"}, PineconeValueError, "name"),
    (
        "update",
        {"name": "a", "target_namespace": 3},
        PineconeTypeError,
        "target_namespace",
    ),
    ("delete", {"name": ""}, PineconeValueError, "name"),
    ("delete", {"name": b"films"}, PineconeTypeError, "name"),
    ("list_paginated", {"limit": -1}, PineconeValueError, "limit"),
    ("list_paginated", {"limit": 2**32}, PineconeValueError, "limit"),
    ("list_paginated", {"limit": "50"}, PineconeTypeError, "limit"),
    ("list_paginated", {"limit": 2.5}, PineconeTypeError, "limit"),
    ("list_paginated", {"limit": True}, PineconeTypeError, "limit"),
]


@pytest.fixture
def sync_index() -> Iterator[Index]:
    client = Index(host=INDEX_HOST, api_key="alias-key")
    yield client
    client.close()


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=INDEX_HOST, api_key="alias-key")
    yield client
    await client.close()


def _register_routes() -> None:
    respx.post(ALIASES_URL).mock(return_value=httpx.Response(200, json=_alias_payload()))
    respx.get(f"{ALIASES_URL}/{ENCODED_ALIAS}").mock(
        return_value=httpx.Response(200, json=_alias_payload())
    )
    respx.patch(f"{ALIASES_URL}/{ENCODED_ALIAS}").mock(
        return_value=httpx.Response(200, json=_alias_payload(target="__default__", updated=UPDATED))
    )
    respx.delete(f"{ALIASES_URL}/{ENCODED_ALIAS}").mock(return_value=httpx.Response(200, json={}))
    respx.get(ALIASES_URL).mock(
        return_value=httpx.Response(
            200, json={"namespace_aliases": [_alias_payload()], "total_count": 1}
        )
    )


def _snapshot(request: httpx.Request) -> tuple[str, str, dict[str, str], Any, str]:
    return (
        request.method,
        request.url.raw_path.decode().split("?")[0],
        dict(request.url.params),
        orjson.loads(request.content) if request.content else None,
        request.headers[API_VERSION_HEADER],
    )


class TestWire:
    @pytest.mark.parametrize(("method", "kwargs", "verb", "path", "query", "body"), _WIRE_CASES)
    @respx.mock
    def test_sync_request(
        self,
        sync_index: Index,
        method: str,
        kwargs: dict[str, Any],
        verb: str,
        path: str,
        query: dict[str, str],
        body: Any,
    ) -> None:
        _register_routes()
        getattr(sync_index.namespace_aliases, method)(**kwargs)
        assert _snapshot(respx.calls.last.request) == (
            verb,
            path,
            query,
            body,
            DATA_PLANE_API_VERSION,
        )

    @pytest.mark.parametrize(("method", "kwargs", "verb", "path", "query", "body"), _WIRE_CASES)
    @respx.mock
    async def test_async_request_matches_sync(
        self,
        sync_index: Index,
        async_index: AsyncIndex,
        method: str,
        kwargs: dict[str, Any],
        verb: str,
        path: str,
        query: dict[str, str],
        body: Any,
    ) -> None:
        _register_routes()
        getattr(sync_index.namespace_aliases, method)(**kwargs)
        sync_snapshot = _snapshot(respx.calls.last.request)
        await getattr(async_index.namespace_aliases, method)(**kwargs)
        assert _snapshot(respx.calls.last.request) == sync_snapshot

    @respx.mock
    def test_timeout_reaches_the_request(self, sync_index: Index) -> None:
        _register_routes()
        sync_index.namespace_aliases.describe(name=ALIAS, timeout=2.5)
        timeouts = respx.calls.last.request.extensions["timeout"]
        assert timeouts["read"] == 2.5


class TestResponses:
    @respx.mock
    def test_create_returns_description(self, sync_index: Index) -> None:
        _register_routes()
        alias = sync_index.namespace_aliases.create(name=ALIAS, target_namespace="films-2026-09")
        assert alias == NamespaceAliasDescription(
            name=ALIAS, target_namespace="films-2026-09", created_at=CREATED, updated_at=CREATED
        )

    @respx.mock
    async def test_async_repoint_returns_new_target(self, async_index: AsyncIndex) -> None:
        _register_routes()
        alias = await async_index.namespace_aliases.update(
            name=ALIAS, target_namespace="__default__"
        )
        assert alias.target_namespace == "__default__"
        assert alias.updated_at == UPDATED

    @respx.mock
    def test_delete_returns_none(self, sync_index: Index) -> None:
        _register_routes()
        assert assert_type(sync_index.namespace_aliases.delete(name=ALIAS), None) is None

    @respx.mock
    def test_list_page_decodes(self, sync_index: Index) -> None:
        _register_routes()
        page = sync_index.namespace_aliases.list_paginated()
        assert isinstance(page, ListNamespaceAliasesResponse)
        assert [a.name for a in page] == [ALIAS]
        assert len(page) == 1
        assert page[0].target_namespace == "films-2026-09"
        assert page["total_count"] == 1
        assert page.pagination is None

    @respx.mock
    def test_list_page_without_total_count_is_a_parsing_error(self, sync_index: Index) -> None:
        respx.get(ALIASES_URL).mock(
            return_value=httpx.Response(200, json={"namespace_aliases": []})
        )
        with pytest.raises(ResponseParsingError, match="total_count"):
            sync_index.namespace_aliases.list_paginated()

    @respx.mock
    async def test_async_list_page_without_total_count_is_a_parsing_error(
        self, async_index: AsyncIndex
    ) -> None:
        respx.get(ALIASES_URL).mock(
            return_value=httpx.Response(200, json={"namespace_aliases": []})
        )
        with pytest.raises(ResponseParsingError, match="total_count"):
            await async_index.namespace_aliases.list_paginated()


_PAGES = [
    {
        "namespace_aliases": [_alias_payload(name="films-a")],
        "pagination": {"next": "tok-2"},
        "total_count": 2,
    },
    {"namespace_aliases": [], "pagination": {"next": "tok-3"}, "total_count": 2},
    {"namespace_aliases": [_alias_payload(name="films-b")], "total_count": 2},
]


class TestPagination:
    @respx.mock
    def test_sync_walks_every_page_and_skips_empty_ones(self, sync_index: Index) -> None:
        route = respx.get(ALIASES_URL).mock(
            side_effect=[httpx.Response(200, json=page) for page in _PAGES]
        )
        pages = list(sync_index.namespace_aliases.list(prefix="films", limit=1))

        assert [[a.name for a in page] for page in pages] == [["films-a"], ["films-b"]]
        sent = [dict(call.request.url.params) for call in route.calls]
        assert sent == [
            {"prefix": "films", "limit": "1"},
            {"prefix": "films", "limit": "1", "paginationToken": "tok-2"},
            {"prefix": "films", "limit": "1", "paginationToken": "tok-3"},
        ]

    @respx.mock
    async def test_async_walk_matches_sync(self, async_index: AsyncIndex) -> None:
        route = respx.get(ALIASES_URL).mock(
            side_effect=[httpx.Response(200, json=page) for page in _PAGES]
        )
        names = [
            [a.name for a in page]
            async for page in async_index.namespace_aliases.list(target_namespace="films-2026-09")
        ]

        assert names == [["films-a"], ["films-b"]]
        assert dict(route.calls[2].request.url.params) == {
            "target_namespace": "films-2026-09",
            "paginationToken": "tok-3",
        }

    @respx.mock
    def test_sync_empty_next_token_ends_the_walk(self, sync_index: Index) -> None:
        page = {
            "namespace_aliases": [_alias_payload()],
            "pagination": {"next": ""},
            "total_count": 1,
        }
        route = respx.get(ALIASES_URL).mock(return_value=httpx.Response(200, json=page))

        assert len(list(sync_index.namespace_aliases.list())) == 1
        assert route.call_count == 1

    @respx.mock
    async def test_async_empty_next_token_ends_the_walk(self, async_index: AsyncIndex) -> None:
        page = {
            "namespace_aliases": [_alias_payload()],
            "pagination": {"next": ""},
            "total_count": 1,
        }
        route = respx.get(ALIASES_URL).mock(return_value=httpx.Response(200, json=page))

        assert len([p async for p in async_index.namespace_aliases.list()]) == 1
        assert route.call_count == 1

    def test_sync_list_is_lazy(self, sync_index: Index) -> None:
        with respx.mock(assert_all_called=False) as mock:
            route = mock.get(ALIASES_URL)
            sync_index.namespace_aliases.list()
            assert not route.called


class TestClientSideRejections:
    @pytest.mark.parametrize(("method", "kwargs", "exc", "param"), _REJECTIONS)
    @respx.mock(assert_all_called=False)
    async def test_rejected_before_any_request_with_the_same_message(
        self,
        sync_index: Index,
        async_index: AsyncIndex,
        method: str,
        kwargs: dict[str, Any],
        exc: type[Exception],
        param: str,
    ) -> None:
        with pytest.raises(exc, match=param) as sync_err:
            getattr(sync_index.namespace_aliases, method)(**kwargs)
        with pytest.raises(exc) as async_err:
            await getattr(async_index.namespace_aliases, method)(**kwargs)

        assert str(async_err.value) == str(sync_err.value)
        assert not respx.calls


class TestErrorMapping:
    @respx.mock
    def test_describe_missing_alias_raises_not_found(self, sync_index: Index) -> None:
        respx.get(f"{ALIASES_URL}/missing").mock(
            return_value=httpx.Response(
                404,
                json={
                    "code": 5,
                    "message": "Namespace alias 'missing' not found on index alias-test.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "ALIAS_NOT_FOUND",
                            "domain": "pinecone.io",
                            "metadata": {"alias_name": "missing"},
                        }
                    ],
                },
            )
        )
        with pytest.raises(NotFoundError, match="not found") as info:
            sync_index.namespace_aliases.describe(name="missing")
        assert info.value.code == "NOT_FOUND"
        assert info.value.reason == "ALIAS_NOT_FOUND"
        assert info.value.details == {"alias_name": "missing"}

    @respx.mock
    async def test_async_create_existing_alias_raises_conflict(
        self, async_index: AsyncIndex
    ) -> None:
        respx.post(ALIASES_URL).mock(
            return_value=httpx.Response(
                409,
                json={
                    "code": 6,
                    "message": "Namespace alias 'films' already exists, pointing to 'films-v1'.",
                    "details": [],
                },
            )
        )
        with pytest.raises(ConflictError, match="already exists") as info:
            await async_index.namespace_aliases.create(name="films", target_namespace="films-v1")
        assert info.value.code == "ALREADY_EXISTS"
        assert info.value.reason is None
        assert info.value.details is None

    @respx.mock
    async def test_deleting_a_targeted_namespace_raises_failed_precondition(
        self, sync_index: Index, async_index: AsyncIndex
    ) -> None:
        metadata = {"alias_count": "1", "namespace": "films-v1", "aliases": "films"}
        respx.delete(f"{BASE_URL}/namespaces/films-v1").mock(
            return_value=httpx.Response(
                400,
                json={
                    "code": 9,
                    "message": "Cannot delete namespace 'films-v1': it is the target of "
                    "namespace aliases 'films'. Repoint or delete those aliases first.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "NAMESPACE_TARGETED_BY_ALIAS",
                            "domain": "pinecone.io",
                            "metadata": metadata,
                        }
                    ],
                },
            )
        )
        with pytest.raises(FailedPreconditionError) as sync_info:
            sync_index.delete_namespace(name="films-v1")
        with pytest.raises(FailedPreconditionError) as async_info:
            await async_index.delete_namespace(name="films-v1")
        for exc in (sync_info.value, async_info.value):
            assert exc.status_code == 400
            assert exc.code == "FAILED_PRECONDITION"
            assert exc.reason == ErrorReason.NAMESPACE_TARGETED_BY_ALIAS
            assert exc.details == metadata

    @respx.mock
    async def test_creating_a_namespace_under_an_alias_name_raises_conflict(
        self, sync_index: Index, async_index: AsyncIndex
    ) -> None:
        metadata = {"alias_name": "films", "target_namespace": "films-v1"}
        respx.post(f"{BASE_URL}/namespaces").mock(
            return_value=httpx.Response(
                409,
                json={
                    "code": 6,
                    "message": "'films' is a namespace alias on index alias-test, not a namespace.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "NAME_IN_USE_BY_ALIAS",
                            "domain": "pinecone.io",
                            "metadata": metadata,
                        }
                    ],
                },
            )
        )
        with pytest.raises(ConflictError) as sync_info:
            sync_index.create_namespace(name="films")
        with pytest.raises(ConflictError) as async_info:
            await async_index.create_namespace(name="films")
        for exc in (sync_info.value, async_info.value):
            assert exc.code == "ALREADY_EXISTS"
            assert exc.reason == ErrorReason.NAME_IN_USE_BY_ALIAS
            assert exc.details == metadata


def _error_info(reason: str, metadata: dict[str, str]) -> dict[str, Any]:
    return {
        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
        "reason": reason,
        "domain": "pinecone.io",
        "metadata": metadata,
    }


class TestAliasRejectionsOnOtherOperations:
    @respx.mock
    async def test_describing_a_namespace_by_an_alias_name_raises_failed_precondition(
        self, sync_index: Index, async_index: AsyncIndex
    ) -> None:
        metadata = {"alias_name": "films", "target_namespace": "films-v1"}
        respx.get(f"{BASE_URL}/namespaces/films").mock(
            return_value=httpx.Response(
                400,
                json={
                    "code": 9,
                    "message": "'films' is a namespace alias, not a namespace. "
                    "Use the namespace alias operations for aliases.",
                    "details": [_error_info("NAMESPACE_OPERATION_ON_ALIAS", metadata)],
                },
            )
        )
        with pytest.raises(FailedPreconditionError) as sync_info:
            sync_index.describe_namespace(name="films")
        with pytest.raises(FailedPreconditionError) as async_info:
            await async_index.describe_namespace(name="films")
        for exc in (sync_info.value, async_info.value):
            assert exc.status_code == 400
            assert exc.code == "FAILED_PRECONDITION"
            assert exc.reason == ErrorReason.NAMESPACE_OPERATION_ON_ALIAS
            assert exc.details == metadata

    @respx.mock
    async def test_a_vector_delete_through_an_alias_raises_write_to_alias(
        self, sync_index: Index, async_index: AsyncIndex
    ) -> None:
        metadata = {"alias_name": "films", "target_namespace": "films-v1"}
        respx.post(f"{BASE_URL}/vectors/delete").mock(
            return_value=httpx.Response(
                400,
                json={
                    "code": 9,
                    "message": "'films' is a namespace alias. "
                    "Writes must target a namespace directly.",
                    "details": [_error_info("WRITE_TO_ALIAS", metadata)],
                },
            )
        )
        with pytest.raises(FailedPreconditionError) as sync_info:
            sync_index.delete(ids=["v1"], namespace="films")
        with pytest.raises(FailedPreconditionError) as async_info:
            await async_index.delete(ids=["v1"], namespace="films")
        for exc in (sync_info.value, async_info.value):
            assert exc.status_code == 400
            assert exc.reason == ErrorReason.WRITE_TO_ALIAS
            assert exc.details == metadata

    @respx.mock
    async def test_a_documents_delete_through_an_alias_carries_no_reason(
        self, sync_index: Index, async_index: AsyncIndex
    ) -> None:
        respx.post(f"{BASE_URL}/namespaces/films/documents/delete").mock(
            return_value=httpx.Response(
                412,
                json={
                    "error": {
                        "code": "FAILED_PRECONDITION",
                        "message": "'films' is a namespace alias. "
                        "Writes must target a namespace directly.",
                    },
                    "status": 412,
                },
            )
        )
        with pytest.raises(FailedPreconditionError) as sync_info:
            sync_index.documents.delete(namespace="films", ids=["d1"])
        with pytest.raises(FailedPreconditionError) as async_info:
            await async_index.documents.delete(namespace="films", ids=["d1"])
        for exc in (sync_info.value, async_info.value):
            assert exc.status_code == 412
            assert exc.reason is None

    @respx.mock
    async def test_aliases_not_enabled_raises_service_error_without_retrying(
        self, sync_index: Index, async_index: AsyncIndex
    ) -> None:
        route = respx.post(ALIASES_URL).mock(
            return_value=httpx.Response(
                501,
                json={
                    "code": 12,
                    "message": "Namespace aliases are not enabled for this index.",
                    "details": [_error_info("NAMESPACE_ALIASES_NOT_ENABLED", {})],
                },
            )
        )
        with pytest.raises(ServiceError) as sync_info:
            sync_index.namespace_aliases.create(name="films", target_namespace="films-v1")
        with pytest.raises(ServiceError) as async_info:
            await async_index.namespace_aliases.create(name="films", target_namespace="films-v1")
        for exc in (sync_info.value, async_info.value):
            assert exc.status_code == 501
            assert exc.code == "UNIMPLEMENTED"
            assert exc.reason == "NAMESPACE_ALIASES_NOT_ENABLED"
        assert route.call_count == 2

    @respx.mock(assert_all_called=False)
    async def test_list_rejects_a_bad_limit_when_iteration_starts(
        self, sync_index: Index, async_index: AsyncIndex
    ) -> None:
        pages = sync_index.namespace_aliases.list(limit=-1)
        with pytest.raises(PineconeValueError, match="limit"):
            next(pages)
        async_pages = async_index.namespace_aliases.list(limit="10")  # type: ignore[arg-type]
        with pytest.raises(PineconeTypeError, match="limit"):
            await async_pages.__anext__()
        assert not respx.calls


_COMPARED_SECTIONS = {"Args", "Returns", "Yields", "Raises"}
_ALL_SECTIONS = _COMPARED_SECTIONS | {"Examples"}


def _sections(doc: str | None) -> dict[str, str]:
    text = inspect.cleandoc(doc or "")
    sections: dict[str, str] = {}
    current: str | None = None
    for line in text.splitlines():
        if line.endswith(":") and line[:-1] in _ALL_SECTIONS:
            current = line[:-1]
            sections[current] = ""
            continue
        if current is not None and line and not line.startswith(" "):
            current = None
        if current is not None:
            sections[current] += line + "\n"
    return {k: v for k, v in sections.items() if k in _COMPARED_SECTIONS}


def _without_timeout_arg(sections: dict[str, str]) -> dict[str, str]:
    kept: list[str] = []
    skipping = False
    for line in sections["Args"].splitlines(keepends=True):
        if line.startswith("    ") and not line.startswith("     "):
            skipping = line.startswith("    timeout (")
        if not skipping:
            kept.append(line)
    args = "".join(kept)
    assert args != sections["Args"], "no timeout entry found in Args"
    return {**sections, "Args": args}


class TestSurfaceParity:
    @pytest.mark.parametrize("method", _METHODS)
    def test_async_signature_matches_sync(self, method: str) -> None:
        sync_sig = inspect.signature(getattr(NamespaceAliases, method))
        async_sig = inspect.signature(getattr(AsyncNamespaceAliases, method))
        assert list(sync_sig.parameters) == list(async_sig.parameters)
        for name, param in sync_sig.parameters.items():
            assert async_sig.parameters[name].kind == param.kind
            assert async_sig.parameters[name].default == param.default
        assert str(async_sig.return_annotation).replace("AsyncIterator", "Iterator") == str(
            sync_sig.return_annotation
        )

    @pytest.mark.parametrize("method", _METHODS)
    def test_grpc_signature_matches_sync(self, method: str) -> None:
        sync_sig = inspect.signature(getattr(NamespaceAliases, method))
        grpc_sig = inspect.signature(getattr(GrpcNamespaceAliases, method))
        assert sync_sig == grpc_sig

    @pytest.mark.parametrize("cls", [AsyncNamespaceAliases, GrpcNamespaceAliases])
    @pytest.mark.parametrize("method", _METHODS)
    def test_documented_contract_matches_sync(self, cls: type, method: str) -> None:
        sync_sections = _sections(getattr(NamespaceAliases, method).__doc__)
        assert "Args" in sync_sections
        other_sections = _sections(getattr(cls, method).__doc__)
        if cls is GrpcNamespaceAliases:
            # The gRPC channel keeps the index deadline as well, so its timeout entry
            # documents different behavior; every other section must still match.
            sync_sections = _without_timeout_arg(sync_sections)
            other_sections = _without_timeout_arg(other_sections)
        assert other_sections == sync_sections

    @pytest.mark.parametrize("cls", [NamespaceAliases, AsyncNamespaceAliases, GrpcNamespaceAliases])
    @pytest.mark.parametrize("method", _METHODS)
    def test_every_parameter_is_keyword_only(self, cls: type, method: str) -> None:
        params = inspect.signature(getattr(cls, method)).parameters
        assert all(
            p.kind is inspect.Parameter.KEYWORD_ONLY for name, p in params.items() if name != "self"
        )


_FLAT_NAMES = [
    "create_namespace_alias",
    "describe_namespace_alias",
    "repoint_namespace_alias",
    "delete_namespace_alias",
    "list_namespace_aliases",
    "list_namespace_aliases_paginated",
]


class TestResourceAccess:
    def test_sync_index_returns_one_cached_resource(self, sync_index: Index) -> None:
        resource = sync_index.namespace_aliases
        assert isinstance(resource, NamespaceAliases)
        assert sync_index.namespace_aliases is resource

    async def test_async_index_returns_one_cached_resource(self, async_index: AsyncIndex) -> None:
        resource = async_index.namespace_aliases
        assert isinstance(resource, AsyncNamespaceAliases)
        assert async_index.namespace_aliases is resource

    @pytest.mark.parametrize("cls", [Index, AsyncIndex, GrpcIndex])
    @pytest.mark.parametrize("name", _FLAT_NAMES)
    def test_no_flat_alias_methods_remain(self, cls: type, name: str) -> None:
        assert not hasattr(cls, name)


class TestModels:
    def test_description_reads_like_a_mapping(self) -> None:
        alias = NamespaceAliasDescription(**_alias_payload())
        assert alias["target_namespace"] == "films-2026-09"
        assert "created_at" in alias
        assert "nope" not in alias
        with pytest.raises(KeyError):
            alias["nope"]
        assert alias.to_dict() == _alias_payload()

    def test_description_requires_every_field(self) -> None:
        with pytest.raises(TypeError):
            NamespaceAliasDescription(name="films", target_namespace="films-v1")  # type: ignore[call-arg]

    def test_list_response_requires_total_count(self) -> None:
        with pytest.raises(TypeError):
            ListNamespaceAliasesResponse()  # type: ignore[call-arg]

    def test_list_response_defaults_to_empty(self) -> None:
        page = ListNamespaceAliasesResponse(total_count=0)
        assert list(page) == []
        assert len(page) == 0
        assert page.total_count == 0
        with pytest.raises(IndexError):
            page[0]

    def test_models_import_from_package_root(self) -> None:
        import pinecone

        assert pinecone.NamespaceAliasDescription is NamespaceAliasDescription
        assert pinecone.ListNamespaceAliasesResponse is ListNamespaceAliasesResponse
