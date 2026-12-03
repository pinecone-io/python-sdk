"""``status_to_py_err`` (rust/src/transport.rs) driven through a real gRPC channel (#47).

The in-process ``VectorService`` from ``tests/unit/conformance/_grpc_harness.py``
aborts the rpc with a chosen status code, message and trailers; the SDK's real
tonic channel receives that status and the real ``status_to_py_err`` turns it
into the Python exception asserted here. Nothing between the server and the
assertion is mocked, so a changed match arm in the Rust mapping fails these
tests.
"""

from __future__ import annotations

from collections.abc import Iterator

import grpc
import httpx
import pytest

from pinecone import RetryConfig
from pinecone._internal.bulk.classify import is_retryable
from pinecone._internal.http_client import _raise_for_status
from pinecone.errors.exceptions import (
    ApiError,
    ConflictError,
    FailedPreconditionError,
    ForbiddenError,
    NotFoundError,
    PineconeConnectionError,
    PineconeError,
    PineconeTimeoutError,
    RateLimitError,
    ServiceError,
    UnauthorizedError,
)
from pinecone.grpc import GrpcIndex
from tests.unit.conformance._grpc_harness import VectorServiceHarness


@pytest.fixture(scope="module")
def harness() -> Iterator[VectorServiceHarness]:
    h = VectorServiceHarness()
    h.start()
    yield h
    h.stop()


@pytest.fixture(scope="module")
def index(harness: VectorServiceHarness) -> Iterator[GrpcIndex]:
    idx = GrpcIndex(host=harness.host, api_key="status-mapping-api-key", secure=False)
    yield idx
    idx.close()


@pytest.fixture(scope="module")
def no_retry_index(harness: VectorServiceHarness) -> Iterator[GrpcIndex]:
    # UNAVAILABLE, RESOURCE_EXHAUSTED and ABORTED are retried by the transport;
    # with no retries the first status is the one mapped, so each test is one rpc.
    idx = GrpcIndex(
        host=harness.host,
        api_key="status-mapping-api-key",
        secure=False,
        retry_config=RetryConfig(max_retries=0),
    )
    yield idx
    idx.close()


@pytest.fixture
def server(harness: VectorServiceHarness) -> VectorServiceHarness:
    harness.reset()
    return harness


def test_not_found_maps_to_not_found_error(server: VectorServiceHarness, index: GrpcIndex) -> None:
    server.abort(
        "Fetch",
        grpc.StatusCode.NOT_FOUND,
        "Namespace missing-ns not found",
        trailing_metadata=(("x-request-id", "req-404"),),
    )

    with pytest.raises(NotFoundError) as info:
        index.fetch(ids=["vec-1"], namespace="missing-ns")

    exc = info.value
    assert type(exc) is NotFoundError
    assert exc.status_code == 404
    assert exc.code == "NOT_FOUND"
    assert exc.message == "Namespace missing-ns not found"
    assert exc.body == {"error": {"code": "NOT_FOUND", "message": "Namespace missing-ns not found"}}
    assert exc.request_id == "req-404"
    assert len(server.calls) == 1


def test_not_found_without_request_id_trailer(
    server: VectorServiceHarness, index: GrpcIndex
) -> None:
    server.abort("Fetch", grpc.StatusCode.NOT_FOUND, "Vector not found")

    with pytest.raises(NotFoundError) as info:
        index.fetch(ids=["vec-1"], namespace="ns")

    assert info.value.request_id is None
    assert info.value.status_code == 404


# The #47 table. ApiError rows carry status_code, code, body and request_id;
# the rest get only the message, so a moved row fails on type, fields or str().
API_ERROR_CASES: list[tuple[grpc.StatusCode, type[ApiError], int]] = [
    (grpc.StatusCode.NOT_FOUND, NotFoundError, 404),
    (grpc.StatusCode.ALREADY_EXISTS, ConflictError, 409),
    (grpc.StatusCode.UNAUTHENTICATED, UnauthorizedError, 401),
    (grpc.StatusCode.PERMISSION_DENIED, ForbiddenError, 403),
    (grpc.StatusCode.INTERNAL, ServiceError, 500),
    (grpc.StatusCode.UNKNOWN, ServiceError, 500),
    (grpc.StatusCode.INVALID_ARGUMENT, ApiError, 400),
    (grpc.StatusCode.FAILED_PRECONDITION, FailedPreconditionError, 412),
    (grpc.StatusCode.RESOURCE_EXHAUSTED, RateLimitError, 429),
    (grpc.StatusCode.ABORTED, ConflictError, 409),
    (grpc.StatusCode.OUT_OF_RANGE, ApiError, 400),
    (grpc.StatusCode.UNIMPLEMENTED, ServiceError, 501),
    (grpc.StatusCode.DATA_LOSS, ServiceError, 500),
    (grpc.StatusCode.CANCELLED, ApiError, 499),
]

NON_API_ERROR_CASES: list[tuple[grpc.StatusCode, str, type[PineconeError]]] = [
    (grpc.StatusCode.DEADLINE_EXCEEDED, "Deadline exceeded", PineconeTimeoutError),
    (grpc.StatusCode.CANCELLED, "Timeout expired", PineconeTimeoutError),
    (grpc.StatusCode.UNAVAILABLE, "upstream connect error", PineconeConnectionError),
]


@pytest.mark.parametrize(
    ("code", "exc_class", "status_code"),
    API_ERROR_CASES,
    ids=[case[0].name for case in API_ERROR_CASES],
)
def test_api_error_codes_map_to_typed_exception(
    server: VectorServiceHarness,
    no_retry_index: GrpcIndex,
    code: grpc.StatusCode,
    exc_class: type[ApiError],
    status_code: int,
) -> None:
    message = f"server said {code.name.lower()}"
    server.abort(
        "Fetch", code, message, trailing_metadata=(("x-pinecone-request-id", "req-fallback"),)
    )

    with pytest.raises(PineconeError) as info:
        no_retry_index.fetch(ids=["vec-1"], namespace="ns")

    exc = info.value
    assert type(exc) is exc_class
    assert isinstance(exc, ApiError)
    assert exc.status_code == status_code
    assert exc.code == code.name
    assert exc.error_code == code.name
    assert exc.reason is None
    assert exc.details is None
    assert exc.message == message
    assert exc.body == {"error": {"code": code.name, "message": message}}
    assert exc.request_id == "req-fallback"
    assert str(exc) == f"[{status_code} {code.name}] {message} (request_id: req-fallback)"
    assert len(server.calls) == 1


# BatchError.retryable for each status. 10.x raised a bare PineconeError for
# ABORTED, CANCELLED, DATA_LOSS, FAILED_PRECONDITION, OUT_OF_RANGE and
# UNIMPLEMENTED, all retryable; the last three are now deterministic failures.
RETRYABLE_BY_CODE: dict[grpc.StatusCode, bool] = {
    grpc.StatusCode.NOT_FOUND: False,
    grpc.StatusCode.ALREADY_EXISTS: False,
    grpc.StatusCode.UNAUTHENTICATED: False,
    grpc.StatusCode.PERMISSION_DENIED: False,
    grpc.StatusCode.INTERNAL: True,
    grpc.StatusCode.UNKNOWN: True,
    grpc.StatusCode.INVALID_ARGUMENT: False,
    grpc.StatusCode.FAILED_PRECONDITION: False,
    grpc.StatusCode.RESOURCE_EXHAUSTED: True,
    grpc.StatusCode.ABORTED: True,
    grpc.StatusCode.OUT_OF_RANGE: False,
    grpc.StatusCode.UNIMPLEMENTED: False,
    grpc.StatusCode.DATA_LOSS: True,
    grpc.StatusCode.CANCELLED: True,
}


@pytest.mark.parametrize("code", list(RETRYABLE_BY_CODE), ids=lambda code: code.name)
def test_bulk_retryable_answer_for_each_api_error_code(
    server: VectorServiceHarness, no_retry_index: GrpcIndex, code: grpc.StatusCode
) -> None:
    server.abort("Fetch", code, f"server said {code.name.lower()}")

    with pytest.raises(ApiError) as info:
        no_retry_index.fetch(ids=["vec-1"], namespace="ns")

    assert is_retryable(info.value) is RETRYABLE_BY_CODE[code]


def test_x_request_id_wins_over_fallback_trailer(
    server: VectorServiceHarness, no_retry_index: GrpcIndex
) -> None:
    server.abort(
        "Fetch",
        grpc.StatusCode.INVALID_ARGUMENT,
        "bad vector",
        trailing_metadata=(
            ("x-pinecone-request-id", "req-fallback"),
            ("x-request-id", "req-primary"),
        ),
    )

    with pytest.raises(ApiError) as info:
        no_retry_index.fetch(ids=["vec-1"], namespace="ns")

    assert info.value.request_id == "req-primary"


@pytest.mark.parametrize(
    ("code", "message", "exc_class"),
    NON_API_ERROR_CASES,
    ids=[f"{case[0].name}-{case[1]}" for case in NON_API_ERROR_CASES],
)
def test_non_api_error_codes_map_to_plain_exception(
    server: VectorServiceHarness,
    no_retry_index: GrpcIndex,
    code: grpc.StatusCode,
    message: str,
    exc_class: type[PineconeError],
) -> None:
    server.abort("Fetch", code, message, trailing_metadata=(("x-request-id", "req-ignored"),))

    with pytest.raises(PineconeError) as info:
        no_retry_index.fetch(ids=["vec-1"], namespace="ns")

    exc = info.value
    assert type(exc) is exc_class
    assert not isinstance(exc, ApiError)
    assert exc.message == message
    assert str(exc) == message
    assert getattr(exc, "status_code", None) is None
    assert getattr(exc, "request_id", None) is None
    assert len(server.calls) == 1


def _proto_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _proto_bytes(field: int, payload: bytes) -> bytes:
    return _proto_varint(field << 3 | 2) + _proto_varint(len(payload)) + payload


def _status_details_bin(
    code: grpc.StatusCode, message: str, reason: str, metadata: dict[str, str]
) -> bytes:
    error_info = _proto_bytes(1, reason.encode()) + _proto_bytes(2, b"pinecone.io")
    for key, value in metadata.items():
        error_info += _proto_bytes(
            3, _proto_bytes(1, key.encode()) + _proto_bytes(2, value.encode())
        )
    any_info = _proto_bytes(1, b"type.googleapis.com/google.rpc.ErrorInfo") + _proto_bytes(
        2, error_info
    )
    return (
        _proto_varint(1 << 3)
        + _proto_varint(code.value[0])
        + _proto_bytes(2, message.encode())
        + _proto_bytes(3, any_info)
    )


def test_failed_precondition_carries_error_info(
    server: VectorServiceHarness, no_retry_index: GrpcIndex
) -> None:
    message = "Cannot delete namespace 'movies' while aliases point at it"
    metadata = {"namespace": "movies", "aliases": "films", "alias_count": "1"}
    details = _status_details_bin(
        grpc.StatusCode.FAILED_PRECONDITION, message, "NAMESPACE_TARGETED_BY_ALIAS", metadata
    )
    server.abort(
        "Fetch",
        grpc.StatusCode.FAILED_PRECONDITION,
        message,
        trailing_metadata=(("grpc-status-details-bin", details),),
    )

    with pytest.raises(FailedPreconditionError) as info:
        no_retry_index.fetch(ids=["vec-1"], namespace="movies")

    exc = info.value
    assert isinstance(exc, PineconeError)
    assert exc.status_code == 412
    assert exc.code == "FAILED_PRECONDITION"
    assert exc.reason == "NAMESPACE_TARGETED_BY_ALIAS"
    assert exc.details == metadata
    assert exc.body == {
        "error": {
            "code": "FAILED_PRECONDITION",
            "message": message,
            "reason": "NAMESPACE_TARGETED_BY_ALIAS",
            "details": metadata,
        }
    }
    assert str(exc) == (
        f"[412 FAILED_PRECONDITION] {message} "
        f"(reason: NAMESPACE_TARGETED_BY_ALIAS, details: {exc.details!r})"
    )


def test_failed_precondition_is_the_same_class_over_rest(
    server: VectorServiceHarness, no_retry_index: GrpcIndex
) -> None:
    """The gateway sends FAILED_PRECONDITION over REST as HTTP 400; both
    transports raise FailedPreconditionError with the same code, reason and
    details, and each keeps its own status_code."""
    message = "Cannot delete namespace 'movies' while aliases point at it"
    metadata = {"namespace": "movies", "aliases": "films", "alias_count": "1"}
    server.abort(
        "Fetch",
        grpc.StatusCode.FAILED_PRECONDITION,
        message,
        trailing_metadata=(
            (
                "grpc-status-details-bin",
                _status_details_bin(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    message,
                    "NAMESPACE_TARGETED_BY_ALIAS",
                    metadata,
                ),
            ),
        ),
    )
    with pytest.raises(FailedPreconditionError) as grpc_info:
        no_retry_index.fetch(ids=["vec-1"], namespace="movies")

    rest_body = {
        "code": grpc.StatusCode.FAILED_PRECONDITION.value[0],
        "message": message,
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": "NAMESPACE_TARGETED_BY_ALIAS",
                "domain": "pinecone.io",
                "metadata": metadata,
            }
        ],
    }
    request = httpx.Request("DELETE", "https://index.example/namespaces/movies")
    with pytest.raises(FailedPreconditionError) as rest_info:
        _raise_for_status(httpx.Response(400, json=rest_body, request=request))

    grpc_exc, rest_exc = grpc_info.value, rest_info.value
    assert (grpc_exc.status_code, rest_exc.status_code) == (412, 400)
    for attr in ("code", "reason", "details", "message"):
        assert getattr(grpc_exc, attr) == getattr(rest_exc, attr)


def test_status_without_error_info_leaves_reason_and_details_none(
    server: VectorServiceHarness, no_retry_index: GrpcIndex
) -> None:
    server.abort("Fetch", grpc.StatusCode.FAILED_PRECONDITION, "Index not ready")

    with pytest.raises(FailedPreconditionError) as info:
        no_retry_index.fetch(ids=["vec-1"], namespace="ns")

    assert info.value.reason is None
    assert info.value.details is None
    assert info.value.typed_details is None


@pytest.mark.parametrize(
    ("code", "exc_class", "status_code"),
    API_ERROR_CASES,
    ids=[case[0].name for case in API_ERROR_CASES],
)
def test_error_info_is_kept_on_every_api_error_code(
    server: VectorServiceHarness,
    no_retry_index: GrpcIndex,
    code: grpc.StatusCode,
    exc_class: type[ApiError],
    status_code: int,
) -> None:
    metadata = {"limit": "100"}
    details = _status_details_bin(code, "boom", "SOME_NEW_REASON", metadata)
    server.abort("Fetch", code, "boom", trailing_metadata=(("grpc-status-details-bin", details),))

    with pytest.raises(PineconeError) as info:
        no_retry_index.fetch(ids=["vec-1"], namespace="ns")

    exc = info.value
    assert type(exc) is exc_class
    assert isinstance(exc, ApiError)
    assert exc.status_code == status_code
    assert exc.code == code.name
    assert exc.reason == "SOME_NEW_REASON"
    assert exc.details == metadata
