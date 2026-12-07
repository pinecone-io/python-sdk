"""Error responses the HTTP status alone does not describe.

The index data plane's error bodies are ``google.rpc.Status`` objects, whose
``code`` names the gRPC status. ``FAILED_PRECONDITION`` arrives over REST as a
400, and only on a 400 does it change the class raised.
"""

from __future__ import annotations

import httpx
import pytest

from pinecone._internal.http_client import _raise_for_status
from pinecone.errors.exceptions import (
    ApiError,
    ConflictError,
    FailedPreconditionError,
    RateLimitError,
    ServiceError,
)

ALIAS_INFO = {
    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
    "reason": "NAMESPACE_TARGETED_BY_ALIAS",
    "domain": "pinecone.io",
    "metadata": {"namespace": "real", "alias_count": "1"},
}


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
