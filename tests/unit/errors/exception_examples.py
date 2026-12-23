"""One example of every exception class the SDK defines, for the pickling check.

Adding an exception class means adding an example here, with arguments its constructor
accepts. ``tests/unit/architecture/test_exception_classes.py`` fails for a class that has
none.
"""

from __future__ import annotations

from pinecone._internal.json_codec import JSONDecodeError, JSONEncodeError
from pinecone.admin.projects import _ProtectedIncompatibleIndexError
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
from pinecone.models.documents.requests import _NotAnIntegerError
from pinecone.models.vectors.query_aggregator import QueryResultsAggregatorInvalidTopKError

EXAMPLES: list[PineconeError] = [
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
    JSONEncodeError("Integer exceeds 64-bit range"),
    JSONDecodeError("Expecting value", '{"matches": }', 12),
    QueryResultsAggregatorInvalidTopKError(0),
    _NotAnIntegerError("'top_k' must be an integer"),
    _ProtectedIncompatibleIndexError("deletion protection is on", 403),
]
