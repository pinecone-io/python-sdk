"""Tests for _raise_for_status error message extraction."""

from __future__ import annotations

import httpx
import pytest

from pinecone._internal.http_client import _raise_for_status
from pinecone.errors.exceptions import ApiError


def _resp(status: int, body: bytes, ct: str = "application/json") -> httpx.Response:
    return httpx.Response(status_code=status, content=body, headers={"content-type": ct})


def test_extracts_message_key() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b'{"message": "Invalid field name"}'))
    assert "Invalid field name" in str(exc_info.value)


def test_extracts_error_key_as_fallback() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b'{"error": "Unsupported operation"}'))
    assert "Unsupported operation" in str(exc_info.value)


def test_extracts_detail_key_as_fallback() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(422, b'{"detail": "Field validation failed"}'))
    assert "Field validation failed" in str(exc_info.value)


def test_includes_body_content_when_no_known_key() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b'{"code": 400, "status": "INVALID_ARGUMENT"}'))
    assert "INVALID_ARGUMENT" in str(exc_info.value)


def test_string_status_names_the_code_over_numeric_http_code() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b'{"code": 400, "status": "INVALID_ARGUMENT"}'))
    assert exc_info.value.code == "INVALID_ARGUMENT"


def test_string_status_alone_is_not_a_code() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b'{"status": "error", "message": "m"}'))
    assert exc_info.value.code is None


def test_defined_grpc_code_wins_over_string_status() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b'{"code": 3, "status": "FOO"}'))
    assert exc_info.value.code == "INVALID_ARGUMENT"


def test_defined_unknown_grpc_code_wins_over_string_status() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b'{"code": 2, "status": "FOO"}'))
    assert exc_info.value.code == "UNKNOWN"


def test_string_unknown_code_wins_over_string_status() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(409, b'{"code": "UNKNOWN", "status": "ALREADY_EXISTS"}'))
    assert exc_info.value.code == "UNKNOWN"


def test_string_code_names_the_code_over_string_status() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(
            _resp(409, b'{"code": "NAME_IN_USE", "status": "ALREADY_EXISTS", "message": "taken"}')
        )
    assert exc_info.value.code == "NAME_IN_USE"


def test_includes_plain_text_body_when_not_json() -> None:
    with pytest.raises(ApiError) as exc_info:
        _raise_for_status(_resp(400, b"Invalid query syntax near '('", ct="text/plain"))
    assert "Invalid query syntax" in str(exc_info.value)


def test_success_does_not_raise() -> None:
    _raise_for_status(_resp(200, b'{"result": "ok"}'))
