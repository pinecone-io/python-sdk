from __future__ import annotations

from pinecone.errors.exceptions import PineconeError, PineconeRuntimeError, PineconeTimeoutError


def test_pinecone_timeout_error_extends_builtin_timeout_error() -> None:
    err = PineconeTimeoutError("timed out")
    assert isinstance(err, TimeoutError)
    assert isinstance(err, PineconeTimeoutError)


def test_pinecone_timeout_error_caught_by_builtin_timeout_error() -> None:
    caught = False
    try:
        raise PineconeTimeoutError("timed out")
    except TimeoutError:
        caught = True
    assert caught


def test_rate_limit_error_extends_api_error() -> None:
    from pinecone.errors.exceptions import ApiError, PineconeError, RateLimitError

    err = RateLimitError("rate limited")
    assert isinstance(err, ApiError)
    assert isinstance(err, PineconeError)


def test_rate_limit_error_caught_by_api_error() -> None:
    from pinecone.errors.exceptions import ApiError, RateLimitError

    caught = False
    try:
        raise RateLimitError("rate limited")
    except ApiError:
        caught = True
    assert caught


def test_pinecone_runtime_error_caught_by_builtin_runtime_error() -> None:
    try:
        raise PineconeRuntimeError("pandas is required for upsert_from_dataframe")
    except RuntimeError as exc:
        caught: BaseException = exc
    assert isinstance(caught, PineconeRuntimeError)
    assert str(caught) == "pandas is required for upsert_from_dataframe"


def test_pinecone_runtime_error_caught_by_pinecone_error() -> None:
    try:
        raise PineconeRuntimeError("pandas is required for upsert_from_dataframe")
    except PineconeError as exc:
        caught: BaseException = exc
    assert isinstance(caught, PineconeRuntimeError)
    assert caught.message == "pandas is required for upsert_from_dataframe"
