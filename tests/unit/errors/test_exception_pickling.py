"""Every SDK exception survives a pickle round trip, as a process pool needs (#860)."""

from __future__ import annotations

import pickle
from typing import Any

import pytest

from pinecone.errors.exceptions import (
    ApiError,
    ConflictError,
    FailedPreconditionError,
    ForbiddenError,
    IndexInitFailedError,
    IndexTerminatedError,
    NotFoundError,
    PayloadTooLargeError,
    PaymentRequiredError,
    PineconeConnectionError,
    PineconeError,
    PineconeRuntimeError,
    PineconeTimeoutError,
    PineconeTypeError,
    PineconeValueError,
    RateLimitError,
    ResponseParsingError,
    ServiceError,
    UnauthorizedError,
)
from pinecone.models.vectors.query_aggregator import QueryResultsAggregatorInvalidTopKError


def _round_trip(error: PineconeError) -> Any:
    return pickle.loads(pickle.dumps(error))  # noqa: S301


_ERRORS = [
    PineconeError("plain"),
    ApiError(
        "Invalid filter",
        400,
        body={"error": {"code": "INVALID_ARGUMENT"}},
        reason="Bad Request",
        headers={"x-pinecone-request-id": "req-1"},
        error_code="INVALID_ARGUMENT",
        request_id="req-1",
    ),
    NotFoundError("Namespace not found"),
    ConflictError(),
    UnauthorizedError(),
    ForbiddenError(),
    PaymentRequiredError(),
    FailedPreconditionError(),
    PayloadTooLargeError(),
    RateLimitError("slow down", retry_after=2.5),
    ServiceError("boom", 503),
    IndexInitFailedError("movie-recommendations"),
    IndexTerminatedError("movie-recommendations", "Terminating"),
    PineconeTimeoutError("timed out", response={"upserted": 3}),
    PineconeConnectionError("connection refused"),
    PineconeValueError("dimension must be positive", "fields.your_vector"),
    PineconeTypeError("expected a list", "records[2].your_vector"),
    PineconeRuntimeError("pandas is required for upsert_from_dataframe"),
    ResponseParsingError("could not decode", cause=KeyError("matches")),
    QueryResultsAggregatorInvalidTopKError(0),
]


@pytest.mark.parametrize("error", _ERRORS, ids=lambda e: type(e).__name__)
def test_round_trip_keeps_type_message_and_attributes(error: PineconeError) -> None:
    restored = _round_trip(error)

    assert type(restored) is type(error)
    assert restored.args == error.args
    assert str(restored) == str(error)
    assert repr(restored) == repr(error)
    assert vars(restored).keys() == vars(error).keys()


def test_api_error_attributes_survive() -> None:
    error = ApiError("bad", 400, body={"error": {"code": "X"}}, request_id="req-9")

    restored = _round_trip(error)

    assert restored.status_code == 400
    assert restored.body == {"error": {"code": "X"}}
    assert restored.request_id == "req-9"
    assert str(restored) == "[400] bad (request_id: req-9)"


def test_index_init_failed_message_is_not_doubled() -> None:
    restored = _round_trip(IndexInitFailedError("movies"))

    assert str(restored) == "Index 'movies' entered InitializationFailed state"
    assert restored.index_name == "movies"


class _CustomError(PineconeError):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def test_user_subclass_round_trips() -> None:
    restored = _round_trip(_CustomError("custom", 7))

    assert isinstance(restored, _CustomError)
    assert restored.code == 7
    assert str(restored) == "custom"
