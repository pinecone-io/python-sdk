"""Exception attributes survive a pickle round trip, as a process pool needs (#860).

``tests/unit/architecture/test_exception_classes.py`` round-trips every class.
"""

from __future__ import annotations

import pickle
from typing import Any

from pinecone.errors.exceptions import (
    ApiError,
    IndexInitFailedError,
    PineconeError,
)


def _round_trip(error: PineconeError) -> Any:
    return pickle.loads(pickle.dumps(error))  # noqa: S301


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
