"""Error responses the HTTP status alone does not describe.

The index data plane can answer with HTTP 200, an empty body and the error in
a ``grpc-status`` header (a request it cannot transcode). Its error bodies are
``google.rpc.Status`` objects, whose ``code`` names the gRPC status.
``FAILED_PRECONDITION`` arrives over REST as a 400, and only on a 400 does it
change the class raised.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
import respx

from pinecone._internal.http_client import _raise_for_status
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors.exceptions import (
    ApiError,
    ConflictError,
    FailedPreconditionError,
    NotFoundError,
    RateLimitError,
    ServiceError,
)
from pinecone.index import Index

HOST = "edge-case-idx.svc.us-east-1-aws.pinecone.io"
DELETE_URL = f"https://{HOST}/vectors/delete"
ALIAS_INFO = {
    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
    "reason": "NAMESPACE_TARGETED_BY_ALIAS",
    "domain": "pinecone.io",
    "metadata": {"namespace": "real", "alias_count": "1"},
}


def _grpc_only(code: str, message: str | None = None) -> httpx.Response:
    headers = {"content-type": "application/grpc", "grpc-status": code}
    if message is not None:
        headers["grpc-message"] = message
    return httpx.Response(200, headers=headers, content=b"")


@pytest.fixture
def index() -> Iterator[Index]:
    client = Index(host=HOST, api_key="test-key")
    yield client
    client.close()


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=HOST, api_key="test-key")
    yield client
    await client.close()


class TestGrpcStatusOnASuccessfulHttpResponse:
    def test_unimplemented_raises_service_error_501(self) -> None:
        with pytest.raises(ServiceError) as excinfo:
            _raise_for_status(_grpc_only("12"))
        assert excinfo.value.status_code == 501
        assert excinfo.value.code == "UNIMPLEMENTED"
        assert "gRPC status UNIMPLEMENTED" in excinfo.value.message

    @pytest.mark.parametrize(
        ("grpc_code", "cls", "status"),
        [
            ("5", NotFoundError, 404),
            ("6", ConflictError, 409),
            ("8", RateLimitError, 429),
            ("9", FailedPreconditionError, 400),
            ("3", ApiError, 400),
            ("14", ServiceError, 503),
            ("99", ServiceError, 500),
        ],
    )
    def test_code_maps_to_the_class_rest_raises_for_its_status(
        self, grpc_code: str, cls: type[ApiError], status: int
    ) -> None:
        with pytest.raises(cls) as excinfo:
            _raise_for_status(_grpc_only(grpc_code))
        assert type(excinfo.value) is cls
        assert excinfo.value.status_code == status

    def test_grpc_message_header_is_percent_decoded(self) -> None:
        with pytest.raises(NotFoundError) as excinfo:
            _raise_for_status(_grpc_only("5", "Namespace%20not%20found"))
        assert excinfo.value.message == "Namespace not found"

    @pytest.mark.parametrize("value", ["0", "", "not-a-number"])
    def test_ok_or_unreadable_status_is_success(self, value: str) -> None:
        _raise_for_status(_grpc_only(value))

    @respx.mock
    def test_a_call_that_discards_the_body_raises(self, index: Index) -> None:
        respx.post(DELETE_URL).mock(return_value=_grpc_only("12"))
        with pytest.raises(ServiceError) as excinfo:
            index.delete(ids=["v-1"], namespace="ns")
        assert excinfo.value.status_code == 501

    @respx.mock
    async def test_async_call_that_discards_the_body_raises(self, async_index: AsyncIndex) -> None:
        respx.post(DELETE_URL).mock(return_value=_grpc_only("12"))
        with pytest.raises(ServiceError) as excinfo:
            await async_index.delete(ids=["v-1"], namespace="ns")
        assert excinfo.value.status_code == 501


class TestRpcStatusBodies:
    def test_code_is_read_when_message_is_absent(self) -> None:
        response = httpx.Response(400, json={"code": 9, "details": [ALIAS_INFO]})
        with pytest.raises(FailedPreconditionError) as excinfo:
            _raise_for_status(response)
        assert excinfo.value.code == "FAILED_PRECONDITION"
        assert excinfo.value.reason == "NAMESPACE_TARGETED_BY_ALIAS"

    def test_failed_precondition_named_as_a_string_on_400(self) -> None:
        response = httpx.Response(400, json={"code": "FAILED_PRECONDITION", "message": "m"})
        with pytest.raises(FailedPreconditionError):
            _raise_for_status(response)

    @pytest.mark.parametrize(
        ("status", "cls"),
        [(409, ConflictError), (429, RateLimitError), (503, ServiceError)],
    )
    def test_failed_precondition_code_does_not_override_other_statuses(
        self, status: int, cls: type[ApiError]
    ) -> None:
        response = httpx.Response(status, json={"code": 9, "message": "m"})
        with pytest.raises(cls) as excinfo:
            _raise_for_status(response)
        assert type(excinfo.value) is cls
        assert excinfo.value.code == "FAILED_PRECONDITION"
