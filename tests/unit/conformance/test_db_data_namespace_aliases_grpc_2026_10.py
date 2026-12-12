"""2026-10 conformance for the five ``NamespaceAliasService`` rpcs, on a real channel.

The SDK's genuine gRPC stack (:class:`GrpcIndex` over the Rust tonic channel)
talks to the in-process server in ``_grpc_harness.py``, which serves
``NamespaceAliasService`` next to ``VectorService`` on one loopback port, as the
SDK reaches both over one connection. The server decodes each request with
protoc-generated code from the vendored proto, and answers with protoc-built
messages the real client must decode.

The timestamps are the part only a real channel can check: they arrive as
``google.protobuf.Timestamp`` and the channel renders them as RFC 3339 strings,
which must equal what the REST API sends for the same instant so that both
transports return the same model. One has whole seconds and one has
microseconds, the two forms the server produces.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import grpc
import pytest
from google.protobuf import timestamp_pb2
from typing_extensions import assert_type

from pinecone.errors.exceptions import (
    ApiError,
    ConflictError,
    ErrorReason,
    FailedPreconditionError,
    NotFoundError,
    ResponseParsingError,
)
from pinecone.grpc import GrpcIndex
from pinecone.models.namespaces.models import (
    ListNamespaceAliasesResponse,
    NamespaceAliasDescription,
)
from tests.unit.conformance import api_op
from tests.unit.conformance._grpc_harness import VectorServiceHarness, status_details_bin

ALIAS = "films"
CREATED_SECONDS = 1_788_264_000
CREATED = "2026-09-01T12:00:00Z"
UPDATED = "2026-09-01T12:00:00.123456Z"

ALIAS_PAYLOAD: dict[str, Any] = {
    "name": ALIAS,
    "target_namespace": "films-2026-09",
    "created_at": CREATED,
    "updated_at": UPDATED,
}


@pytest.fixture(scope="module")
def harness() -> Iterator[VectorServiceHarness]:
    h = VectorServiceHarness()
    h.start()
    yield h
    h.stop()


@pytest.fixture(scope="module")
def index(harness: VectorServiceHarness) -> Iterator[GrpcIndex]:
    idx = GrpcIndex(host=harness.host, api_key="conformance-api-key", secure=False)
    yield idx
    idx.close()


@pytest.fixture
def server(harness: VectorServiceHarness) -> VectorServiceHarness:
    harness.reset()
    return harness


def _proto_alias(pb2: Any, target: str = "films-2026-09", **overrides: Any) -> Any:
    fields: dict[str, Any] = {
        "name": ALIAS,
        "target_namespace": target,
        "created_at": timestamp_pb2.Timestamp(seconds=CREATED_SECONDS),
        "updated_at": timestamp_pb2.Timestamp(seconds=CREATED_SECONDS, nanos=123_456_000),
    }
    fields.update(overrides)
    return pb2.NamespaceAliasDescription(**{k: v for k, v in fields.items() if v is not None})


@api_op("db_data_grpc:CreateNamespaceAlias")
def test_create_namespace_alias(claim: Any, server: VectorServiceHarness, index: GrpcIndex) -> None:
    server.respond("CreateNamespaceAlias", _proto_alias(server.pb2))

    alias = index.namespace_aliases.create(name=ALIAS, target_namespace="films-2026-09")

    call = server.single_call()
    assert (call.request.name, call.request.target_namespace) == (ALIAS, "films-2026-09")
    assert alias == NamespaceAliasDescription(**ALIAS_PAYLOAD)

    claim.assert_grpc_request(call.method)
    claim.assert_api_version(call.metadata)
    claim.assert_roundtrip(NamespaceAliasDescription, ALIAS_PAYLOAD, optional_absent=[])


@api_op("db_data_grpc:DescribeNamespaceAlias")
def test_describe_namespace_alias(
    claim: Any, server: VectorServiceHarness, index: GrpcIndex
) -> None:
    server.respond("DescribeNamespaceAlias", _proto_alias(server.pb2))

    alias = index.namespace_aliases.describe(name=ALIAS)

    call = server.single_call()
    assert call.request.alias_name == ALIAS
    assert (alias.created_at, alias.updated_at) == (CREATED, UPDATED)

    claim.assert_grpc_request(call.method)
    claim.assert_api_version(call.metadata)
    claim.assert_roundtrip(NamespaceAliasDescription, ALIAS_PAYLOAD, optional_absent=[])


@api_op("db_data_grpc:RepointNamespaceAlias")
def test_repoint_namespace_alias(
    claim: Any, server: VectorServiceHarness, index: GrpcIndex
) -> None:
    server.respond("RepointNamespaceAlias", _proto_alias(server.pb2, target="__default__"))

    alias = index.namespace_aliases.update(name=ALIAS, target_namespace="__default__")

    call = server.single_call()
    assert (call.request.alias_name, call.request.target_namespace) == (ALIAS, "__default__")
    assert alias.target_namespace == "__default__"

    claim.assert_grpc_request(call.method)
    claim.assert_api_version(call.metadata)
    claim.assert_roundtrip(
        NamespaceAliasDescription,
        {**ALIAS_PAYLOAD, "target_namespace": "__default__"},
        optional_absent=[],
    )


@api_op("db_data_grpc:DeleteNamespaceAlias")
def test_delete_namespace_alias(claim: Any, server: VectorServiceHarness, index: GrpcIndex) -> None:
    server.respond("DeleteNamespaceAlias", server.pb2.DeleteNamespaceAliasResponse())

    returned = assert_type(index.namespace_aliases.delete(name=ALIAS), None)

    call = server.single_call()
    assert call.request.alias_name == ALIAS

    claim.assert_grpc_request(call.method)
    claim.assert_api_version(call.metadata)
    claim.assert_no_response_body(returned)


@api_op("db_data_grpc:ListNamespaceAliases")
def test_list_namespace_aliases(claim: Any, server: VectorServiceHarness, index: GrpcIndex) -> None:
    pb2 = server.pb2
    server.respond(
        "ListNamespaceAliases",
        pb2.ListNamespaceAliasesResponse(
            namespace_aliases=[_proto_alias(pb2)],
            pagination=pb2.Pagination(next="page-2"),
            total_count=3,
        ),
    )

    page = index.namespace_aliases.list_paginated(
        prefix="fil", target_namespace="films-2026-09", limit=1, pagination_token="page-1"
    )

    call = server.single_call()
    assert call.request.prefix == "fil"
    assert call.request.target_namespace == "films-2026-09"
    assert call.request.limit == 1
    assert call.request.pagination_token == "page-1"
    assert [a.name for a in page] == [ALIAS]
    assert page.pagination is not None and page.pagination.next == "page-2"
    assert page.total_count == 3

    claim.assert_grpc_request(call.method)
    claim.assert_api_version(call.metadata)
    claim.assert_roundtrip(
        ListNamespaceAliasesResponse,
        {"namespace_aliases": [ALIAS_PAYLOAD], "pagination": {"next": "page-2"}, "total_count": 3},
        optional_absent=["pagination"],
    )


def test_unset_list_filters_stay_unset_on_the_wire(
    server: VectorServiceHarness, index: GrpcIndex
) -> None:
    server.respond("ListNamespaceAliases", server.pb2.ListNamespaceAliasesResponse(total_count=0))

    page = index.namespace_aliases.list_paginated()

    request = server.single_call().request
    for field in ("prefix", "target_namespace", "limit", "pagination_token"):
        assert not request.HasField(field), field
    assert (len(page), page.pagination) == (0, None)


def test_server_judges_the_page_size_range(server: VectorServiceHarness, index: GrpcIndex) -> None:
    server.abort(
        "ListNamespaceAliases",
        grpc.StatusCode.INVALID_ARGUMENT,
        "limit must be between 1 and 100",
    )

    with pytest.raises(ApiError) as info:
        index.namespace_aliases.list_paginated(limit=2**32 - 1)

    assert server.single_call().request.limit == 2**32 - 1
    assert info.value.status_code == 400
    assert info.value.code == "INVALID_ARGUMENT"


def _abort_with_reason(
    server: VectorServiceHarness,
    rpc: str,
    code: grpc.StatusCode,
    message: str,
    reason: str,
    metadata: dict[str, str],
) -> None:
    server.abort(
        rpc,
        code,
        message,
        trailing_metadata=(
            ("grpc-status-details-bin", status_details_bin(code, message, reason, metadata)),
        ),
    )


def test_missing_alias_raises_not_found(server: VectorServiceHarness, index: GrpcIndex) -> None:
    _abort_with_reason(
        server,
        "DescribeNamespaceAlias",
        grpc.StatusCode.NOT_FOUND,
        "Namespace alias 'films' not found on index conformance.",
        "ALIAS_NOT_FOUND",
        {"alias_name": ALIAS},
    )

    with pytest.raises(NotFoundError, match="not found") as info:
        index.namespace_aliases.describe(name=ALIAS)

    assert info.value.code == "NOT_FOUND"
    assert info.value.reason == "ALIAS_NOT_FOUND"
    assert info.value.details == {"alias_name": ALIAS}


def test_deleting_a_targeted_namespace_raises_failed_precondition(
    server: VectorServiceHarness, index: GrpcIndex
) -> None:
    metadata = {"alias_count": "1", "namespace": "films-2026-09", "aliases": ALIAS}
    _abort_with_reason(
        server,
        "DeleteNamespace",
        grpc.StatusCode.FAILED_PRECONDITION,
        "Cannot delete namespace 'films-2026-09': it is the target of namespace aliases "
        "'films'. Repoint or delete those aliases first.",
        "NAMESPACE_TARGETED_BY_ALIAS",
        metadata,
    )

    with pytest.raises(FailedPreconditionError) as info:
        index.delete_namespace(name="films-2026-09")

    assert info.value.status_code == 412
    assert info.value.code == "FAILED_PRECONDITION"
    assert info.value.reason == ErrorReason.NAMESPACE_TARGETED_BY_ALIAS
    assert info.value.details == metadata


def test_creating_a_namespace_under_an_alias_name_raises_conflict(
    server: VectorServiceHarness, index: GrpcIndex
) -> None:
    metadata = {"alias_name": ALIAS, "target_namespace": "films-2026-09"}
    _abort_with_reason(
        server,
        "CreateNamespace",
        grpc.StatusCode.ALREADY_EXISTS,
        "'films' is a namespace alias on index conformance, not a namespace.",
        "NAME_IN_USE_BY_ALIAS",
        metadata,
    )

    with pytest.raises(ConflictError) as info:
        index.create_namespace(name=ALIAS)

    assert info.value.code == "ALREADY_EXISTS"
    assert info.value.reason == ErrorReason.NAME_IN_USE_BY_ALIAS
    assert info.value.details == metadata


def test_a_reply_without_a_timestamp_is_a_parsing_error(
    server: VectorServiceHarness, index: GrpcIndex
) -> None:
    server.respond("DescribeNamespaceAlias", _proto_alias(server.pb2, updated_at=None))

    with pytest.raises(ResponseParsingError, match="updated_at"):
        index.namespace_aliases.describe(name=ALIAS)


def test_a_list_reply_without_total_count_is_a_parsing_error(
    server: VectorServiceHarness, index: GrpcIndex
) -> None:
    server.respond("ListNamespaceAliases", server.pb2.ListNamespaceAliasesResponse())

    with pytest.raises(ResponseParsingError, match="total_count"):
        index.namespace_aliases.list_paginated()
