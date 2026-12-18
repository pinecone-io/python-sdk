"""Unit tests for retry transport wrappers."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from pinecone._internal.config import PineconeConfig, RetryConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import (
    NO_RETRY_AFTER_SEND,
    HTTPClient,
    _AsyncRetryTransport,
    _RetryTransport,
)
from pinecone.errors.exceptions import ApiError

BASE_URL = "https://api.pinecone.io"

_NON_JSON_BODIES = [b"<html><body>Too Many Requests</body></html>", b""]


# ---------------------------------------------------------------------------
# Helpers — fake transports that return a sequence of canned responses
# ---------------------------------------------------------------------------


class _FakeTransport(httpx.BaseTransport):
    """Sync transport that returns responses from a pre-configured list."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self._call_count = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return self._responses[idx]

    def close(self) -> None:
        pass

    @property
    def call_count(self) -> int:
        return self._call_count


class _FakeAsyncTransport(httpx.AsyncBaseTransport):
    """Async transport that returns responses from a pre-configured list."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self._call_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return self._responses[idx]

    async def aclose(self) -> None:
        pass

    @property
    def call_count(self) -> int:
        return self._call_count


def _make_response(status_code: int, **kwargs: Any) -> httpx.Response:
    """Create an httpx.Response with a mock close/aclose for tracking."""
    resp = httpx.Response(status_code, **kwargs)
    resp.close = MagicMock()  # type: ignore[method-assign]
    resp.aclose = AsyncMock()  # type: ignore[method-assign]
    return resp


def _close_mock(resp: httpx.Response) -> MagicMock:
    assert isinstance(resp.close, MagicMock)
    return resp.close


def _aclose_mock(resp: httpx.Response) -> AsyncMock:
    assert isinstance(resp.aclose, AsyncMock)
    return resp.aclose


class _TrackingTransport(httpx.BaseTransport):
    """Sync transport that returns trackable responses."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self._call_count = 0
        self.returned_responses: list[httpx.Response] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        resp = self._responses[idx]
        self.returned_responses.append(resp)
        return resp

    def close(self) -> None:
        pass

    @property
    def call_count(self) -> int:
        return self._call_count


class _TrackingAsyncTransport(httpx.AsyncBaseTransport):
    """Async transport that returns trackable responses."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self._call_count = 0
        self.returned_responses: list[httpx.Response] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        resp = self._responses[idx]
        self.returned_responses.append(resp)
        return resp

    async def aclose(self) -> None:
        pass

    @property
    def call_count(self) -> int:
        return self._call_count


def _make_request() -> httpx.Request:
    return httpx.Request("GET", "https://api.pinecone.io/indexes")


# ---------------------------------------------------------------------------
# Sync _RetryTransport tests
# ---------------------------------------------------------------------------


class TestSyncRetryTransport:
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_retries_on_500(self, mock_sleep: Any) -> None:
        fake = _FakeTransport(
            [
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 3
        assert mock_sleep.call_count == 2

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_retries_on_502(self, mock_sleep: Any) -> None:
        fake = _FakeTransport(
            [
                httpx.Response(502, json={"message": "bad gateway"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_retries_on_429(self, mock_sleep: Any) -> None:
        """429 is now retried by default."""
        fake = _FakeTransport(
            [
                httpx.Response(429, json={"message": "rate limited"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_no_retry_on_400(self, mock_sleep: Any) -> None:
        fake = _FakeTransport(
            [
                httpx.Response(400, json={"message": "bad request"}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 400
        assert fake.call_count == 1
        mock_sleep.assert_not_called()

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_exhausts_retries(self, mock_sleep: Any) -> None:
        fake = _FakeTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            # max_retries=4 → 5 total attempts (initial + 4 retries)
            retry_config=RetryConfig(max_retries=4, backoff_factor=2.0, max_wait=0.01),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 503
        assert fake.call_count == 5
        assert mock_sleep.call_count == 4

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_retries_post(self, mock_sleep: Any) -> None:
        """POST requests are retried on retryable status codes."""
        fake = _FakeTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        request = httpx.Request("POST", "https://api.pinecone.io/test")
        response = transport.handle_request(request)
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_retries_delete(self, mock_sleep: Any) -> None:
        """DELETE requests are retried on retryable status codes."""
        fake = _FakeTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        request = httpx.Request("DELETE", "https://api.pinecone.io/test")
        response = transport.handle_request(request)
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_retries_put_and_patch(self, mock_sleep: Any) -> None:
        """PUT and PATCH requests are retried on retryable status codes."""
        for method in ("PUT", "PATCH"):
            fake = _FakeTransport(
                [
                    httpx.Response(500, json={"message": "error"}),
                    httpx.Response(200, json={"ok": True}),
                ]
            )
            transport = _RetryTransport(
                transport=fake,  # type: ignore[arg-type]
                retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
            )
            request = httpx.Request(method, "https://api.pinecone.io/test")
            response = transport.handle_request(request)
            assert response.status_code == 200, f"{method} should be retried"
            assert fake.call_count == 2, f"{method} should have 2 attempts"

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_retries_head(self, mock_sleep: Any) -> None:
        """HEAD requests are retried."""
        fake = _FakeTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        request = httpx.Request("HEAD", "https://api.pinecone.io/test")
        response = transport.handle_request(request)
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_backoff_delays(self, mock_sleep: Any, mock_uniform: Any) -> None:
        """Verify decorrelated jitter backoff: uniform(base, prev*3) capped at max_wait."""
        fake = _FakeTransport(
            [
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=100.0),
        )
        transport.handle_request(_make_request())
        # Decorrelated jitter: uniform(base, min(max_wait, prev*3))
        # attempt 0: prev=2.0 (=base), upper=min(100, 6.0)=6.0,  args=(2.0, 6.0)
        # attempt 1: prev=6.0,          upper=min(100, 18.0)=18.0, args=(2.0, 18.0)
        # attempt 2: prev=18.0,         upper=min(100, 54.0)=54.0, args=(2.0, 54.0)
        uniform_calls = [(c.args[0], c.args[1]) for c in mock_uniform.call_args_list]
        assert uniform_calls == [(2.0, 6.0), (2.0, 18.0), (2.0, 54.0)]
        # With mock returning upper bound, delays are [6.0, 18.0, 54.0]
        delays = [call.args[0] for call in mock_sleep.call_args_list]
        assert delays == [6.0, 18.0, 54.0]

    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_backoff_capped(self, mock_sleep: Any, mock_uniform: Any) -> None:
        """Verify sync backoff is capped at max_wait."""
        fake = _FakeTransport(
            [
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            # max_retries=4 → 5 total attempts (initial + 4 retries) = 4 sleeps
            retry_config=RetryConfig(
                max_retries=4,
                backoff_factor=2.0,
                max_wait=3.0,
            ),
        )
        transport.handle_request(_make_request())
        delays = [call.args[0] for call in mock_sleep.call_args_list]
        # base=2.0, max_wait=3.0; attempt 0: upper=min(3,6)=3, all subsequent same
        assert delays == [3.0, 3.0, 3.0, 3.0]

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_closes_discarded_responses(self, mock_sleep: Any) -> None:
        """Discarded responses must be closed to release connections back to the pool."""
        responses = [
            _make_response(500, json={"message": "error"}),
            _make_response(503, json={"message": "unavailable"}),
            _make_response(200, json={"ok": True}),
        ]
        fake = _TrackingTransport(responses)
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        result = transport.handle_request(_make_request())
        assert result.status_code == 200
        # The first two (retried) responses should have been closed
        _close_mock(responses[0]).assert_called_once()
        _close_mock(responses[1]).assert_called_once()
        # The final (returned) response should NOT be closed
        _close_mock(responses[2]).assert_not_called()

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_post_retries_on_server_error(self, mock_sleep: Any) -> None:
        """POST retries on server error: 503 twice then 200 = 3 total requests."""
        fake = _FakeTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=0.01),
        )
        request = httpx.Request("POST", "https://api.pinecone.io/test")
        response = transport.handle_request(request)
        assert response.status_code == 200
        assert fake.call_count == 3

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_put_retries_on_server_error(self, mock_sleep: Any) -> None:
        """PUT retries on server error: 503 twice then 200 = 3 total requests."""
        fake = _FakeTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=0.01),
        )
        request = httpx.Request("PUT", "https://api.pinecone.io/test")
        response = transport.handle_request(request)
        assert response.status_code == 200
        assert fake.call_count == 3

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_retries_on_429_rate_limit(self, mock_sleep: Any) -> None:
        """429 triggers retries: 429 twice then 200 = 3 total requests."""
        fake = _FakeTransport(
            [
                httpx.Response(429, json={"message": "rate limited"}),
                httpx.Response(429, json={"message": "rate limited"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=0.01),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 3

    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_retry_after_header_respected(self, mock_sleep: Any, mock_uniform: Any) -> None:
        """When Retry-After header is present, delay is ra + uniform(0, ra*0.5) smear."""
        fake = _FakeTransport(
            [
                httpx.Response(
                    429,
                    headers={"Retry-After": "2.5"},
                    json={"message": "rate limited"},
                ),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=60.0),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2
        # smear = uniform(0.0, 1.25) → mock returns 1.25; total = 2.5 + 1.25 = 3.75
        mock_uniform.assert_called_once_with(0.0, 1.25)
        mock_sleep.assert_called_once_with(3.75)

    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_retry_after_header_invalid_falls_back_to_backoff(
        self, mock_sleep: Any, mock_uniform: Any
    ) -> None:
        """When Retry-After header is invalid, computed backoff is used instead."""
        fake = _FakeTransport(
            [
                httpx.Response(
                    503,
                    headers={"Retry-After": "not-a-number"},
                    json={"message": "unavailable"},
                ),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=60.0),
        )
        response = transport.handle_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2
        # Decorrelated jitter for attempt 0: base=2.0, prev=2.0, upper=min(60,6)=6.0
        mock_uniform.assert_called_once_with(2.0, 6.0)
        mock_sleep.assert_called_once_with(6.0)  # mock returns upper bound

    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_decorrelated_jitter_backoff_range(self, mock_sleep: Any, mock_uniform: Any) -> None:
        """Decorrelated jitter: uniform(base, min(max_wait, prev*3)) for each attempt."""
        fake = _FakeTransport(
            [
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=60.0),
        )
        transport.handle_request(_make_request())
        # 2 sleeps for 2 retried 500 responses
        # attempt 0: base=2.0, prev=2.0, upper=min(60,6)=6.0,  args=(2.0, 6.0)
        # attempt 1: prev=6.0,           upper=min(60,18)=18.0, args=(2.0, 18.0)
        uniform_calls = [(c.args[0], c.args[1]) for c in mock_uniform.call_args_list]
        assert uniform_calls == [(2.0, 6.0), (2.0, 18.0)]

    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_backoff_capped_at_max_wait(self, mock_sleep: Any, mock_uniform: Any) -> None:
        """Backoff is capped at max_wait even when prev*3 would exceed it."""
        fake = _FakeTransport([httpx.Response(500, json={"message": "error"})] * 5)
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=10.0, max_wait=30.0),
        )
        transport.handle_request(_make_request())
        # base=10.0; attempt 0: prev=10.0, upper=min(30,30)=30, args=(10.0, 30.0)
        # subsequent: prev=30.0, upper=min(30,90)=30, all args=(10.0, 30.0)
        uniform_calls = [(c.args[0], c.args[1]) for c in mock_uniform.call_args_list]
        assert uniform_calls[0] == (10.0, 30.0)
        assert uniform_calls[1] == (10.0, 30.0)

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_closes_all_on_exhaustion(self, mock_sleep: Any) -> None:
        """When retries are exhausted, all intermediate responses are closed."""
        responses = [
            _make_response(500, json={"message": "error"}),
            _make_response(500, json={"message": "error"}),
            _make_response(500, json={"message": "error"}),
        ]
        fake = _TrackingTransport(responses)
        transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            # max_retries=2 → 3 total attempts (initial + 2 retries)
            retry_config=RetryConfig(max_retries=2, backoff_factor=2.0, max_wait=0.01),
        )
        result = transport.handle_request(_make_request())
        assert result.status_code == 500
        assert fake.call_count == 3
        # First two discarded responses closed; last one returned as-is
        _close_mock(responses[0]).assert_called_once()
        _close_mock(responses[1]).assert_called_once()
        _close_mock(responses[2]).assert_not_called()


# ---------------------------------------------------------------------------
# Async _AsyncRetryTransport tests
# ---------------------------------------------------------------------------


class TestAsyncRetryTransport:
    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_retries_on_500(self, mock_sleep: Any) -> None:
        fake = _FakeAsyncTransport(
            [
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        response = await transport.handle_async_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 3

    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_retries_on_503(self, mock_sleep: Any) -> None:
        fake = _FakeAsyncTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        response = await transport.handle_async_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 3

    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_retries_on_429(self, mock_sleep: Any) -> None:
        """429 is now retried by default."""
        fake = _FakeAsyncTransport(
            [
                httpx.Response(429, json={"message": "rate limited"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        response = await transport.handle_async_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_exhausts_retries(self, mock_sleep: Any) -> None:
        fake = _FakeAsyncTransport(
            [
                httpx.Response(502, json={"message": "bad gateway"}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            # max_retries=4 → 5 total attempts (initial + 4 retries)
            retry_config=RetryConfig(max_retries=4, backoff_factor=2.0, max_wait=0.01),
        )
        response = await transport.handle_async_request(_make_request())
        assert response.status_code == 502
        assert fake.call_count == 5
        assert mock_sleep.call_count == 4

    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_retries_post(self, mock_sleep: Any) -> None:
        """POST requests are retried on retryable status codes."""
        fake = _FakeAsyncTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        request = httpx.Request("POST", "https://api.pinecone.io/test")
        response = await transport.handle_async_request(request)
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_retries_delete(self, mock_sleep: Any) -> None:
        """DELETE requests are retried on retryable status codes."""
        fake = _FakeAsyncTransport(
            [
                httpx.Response(503, json={"message": "unavailable"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        request = httpx.Request("DELETE", "https://api.pinecone.io/test")
        response = await transport.handle_async_request(request)
        assert response.status_code == 200
        assert fake.call_count == 2

    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_backoff_capped(self, mock_sleep: Any, mock_uniform: Any) -> None:
        """Verify async backoff is capped at max_wait."""
        fake = _FakeAsyncTransport(
            [
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
                httpx.Response(500, json={"message": "error"}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            # max_retries=4 → 5 total attempts (initial + 4 retries) = 4 sleeps
            retry_config=RetryConfig(
                max_retries=4,
                backoff_factor=2.0,
                max_wait=3.0,
            ),
        )
        await transport.handle_async_request(_make_request())
        delays = [call.args[0] for call in mock_sleep.call_args_list]
        # base=2.0, max_wait=3.0; attempt 0: upper=min(3,6)=3, all subsequent same
        assert delays == [3.0, 3.0, 3.0, 3.0]

    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_closes_discarded_responses(self, mock_sleep: Any) -> None:
        """Discarded responses must be aclosed to release connections back to the pool."""
        responses = [
            _make_response(500, json={"message": "error"}),
            _make_response(502, json={"message": "bad gateway"}),
            _make_response(200, json={"ok": True}),
        ]
        fake = _TrackingAsyncTransport(responses)
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        result = await transport.handle_async_request(_make_request())
        assert result.status_code == 200
        # The first two (retried) responses should have been aclosed
        _aclose_mock(responses[0]).assert_awaited_once()
        _aclose_mock(responses[1]).assert_awaited_once()
        # The final (returned) response should NOT be aclosed
        _aclose_mock(responses[2]).assert_not_awaited()

    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_closes_all_on_exhaustion(self, mock_sleep: Any) -> None:
        """When retries are exhausted, all intermediate responses are aclosed."""
        responses = [
            _make_response(503, json={"message": "unavailable"}),
            _make_response(503, json={"message": "unavailable"}),
            _make_response(503, json={"message": "unavailable"}),
        ]
        fake = _TrackingAsyncTransport(responses)
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            # max_retries=2 → 3 total attempts (initial + 2 retries)
            retry_config=RetryConfig(max_retries=2, backoff_factor=2.0, max_wait=0.01),
        )
        result = await transport.handle_async_request(_make_request())
        assert result.status_code == 503
        assert fake.call_count == 3
        # First two discarded responses aclosed; last one returned as-is
        _aclose_mock(responses[0]).assert_awaited_once()
        _aclose_mock(responses[1]).assert_awaited_once()
        _aclose_mock(responses[2]).assert_not_awaited()

    @pytest.mark.asyncio
    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._async_retry_sleep", new_callable=AsyncMock)
    async def test_async_retry_after_header_respected(
        self, mock_sleep: AsyncMock, mock_uniform: Any
    ) -> None:
        """When Retry-After is present (async), delay is ra + uniform(0, ra*0.5) smear."""
        fake = _FakeAsyncTransport(
            [
                httpx.Response(
                    429, headers={"Retry-After": "2.5"}, json={"message": "rate limited"}
                ),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=60.0),
        )
        response = await transport.handle_async_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2
        # smear = uniform(0.0, 1.25) → mock returns 1.25; total = 2.5 + 1.25 = 3.75
        mock_uniform.assert_called_once_with(0.0, 1.25)
        mock_sleep.assert_awaited_once_with(3.75)

    @pytest.mark.asyncio
    @patch("pinecone._internal.http_client.random.uniform", side_effect=lambda a, b: b)
    @patch("pinecone._internal.http_client._async_retry_sleep", new_callable=AsyncMock)
    async def test_async_retry_after_header_invalid_falls_back_to_backoff(
        self, mock_sleep: AsyncMock, mock_uniform: Any
    ) -> None:
        """When Retry-After is unparseable (async), use computed backoff instead."""
        fake = _FakeAsyncTransport(
            [
                httpx.Response(
                    503, headers={"Retry-After": "not-a-number"}, json={"message": "unavailable"}
                ),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=3, backoff_factor=2.0, max_wait=60.0),
        )
        response = await transport.handle_async_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2
        # Decorrelated jitter for attempt 0: base=2.0, prev=2.0, upper=min(60,6)=6.0
        mock_uniform.assert_called_once_with(2.0, 6.0)
        mock_sleep.assert_awaited_once_with(6.0)


# ---------------------------------------------------------------------------
# Integration: HTTPClient uses retry transport
# ---------------------------------------------------------------------------


class TestHTTPClientRetryIntegration:
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_client_retries_500_then_raises(self, mock_sleep: Any) -> None:
        """HTTPClient wraps transport with _RetryTransport; 500s are retried then raised."""
        config = PineconeConfig(api_key="test-key", host=BASE_URL)
        client = HTTPClient(config, api_version=CONTROL_PLANE_API_VERSION)

        # Replace the inner transport with our fake
        fake = _FakeTransport(
            [
                httpx.Response(500, json={"message": "server error"}),
            ]
        )
        retry_transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            # max_retries=2 → 3 total attempts (initial + 2 retries)
            retry_config=RetryConfig(max_retries=2, backoff_factor=2.0, max_wait=0.01),
        )
        client._client._transport = retry_transport

        with pytest.raises(ApiError) as exc_info:
            client.get("/indexes")
        assert exc_info.value.status_code == 500
        assert fake.call_count == 3

    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_client_retries_then_succeeds(self, mock_sleep: Any) -> None:
        config = PineconeConfig(api_key="test-key", host=BASE_URL)
        client = HTTPClient(config, api_version=CONTROL_PLANE_API_VERSION)

        fake = _FakeTransport(
            [
                httpx.Response(502, json={"message": "bad gateway"}),
                httpx.Response(200, json={"indexes": []}),
            ]
        )
        retry_transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=5, backoff_factor=2.0, max_wait=0.01),
        )
        client._client._transport = retry_transport

        resp = client.get("/indexes")
        assert resp.status_code == 200
        assert fake.call_count == 2

    @pytest.mark.parametrize("body", _NON_JSON_BODIES)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_client_retries_a_429_whose_body_is_not_json(
        self, mock_sleep: Any, body: bytes
    ) -> None:
        client = HTTPClient(
            PineconeConfig(api_key="test-key", host=BASE_URL),
            api_version=CONTROL_PLANE_API_VERSION,
        )
        fake = _FakeTransport([httpx.Response(429, content=body), httpx.Response(200, json={})])
        client._client._transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=2, backoff_factor=2.0, max_wait=0.01),
        )

        assert client.get("/indexes").status_code == 200
        assert fake.call_count == 2

    @pytest.mark.parametrize("body", _NON_JSON_BODIES)
    @patch("pinecone._internal.http_client._retry_sleep")
    def test_sync_client_maps_an_error_whose_body_is_not_json(
        self, mock_sleep: Any, body: bytes
    ) -> None:
        client = HTTPClient(
            PineconeConfig(api_key="test-key", host=BASE_URL),
            api_version=CONTROL_PLANE_API_VERSION,
        )
        fake = _FakeTransport([httpx.Response(400, content=body)])
        client._client._transport = _RetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=2, backoff_factor=2.0, max_wait=0.01),
        )

        with pytest.raises(ApiError) as exc_info:
            client.get("/indexes")
        assert exc_info.value.status_code == 400
        assert fake.call_count == 1

    @pytest.mark.parametrize("body", _NON_JSON_BODIES)
    @patch("pinecone._internal.http_client._async_retry_sleep")
    @pytest.mark.asyncio
    async def test_async_transport_retries_a_429_whose_body_is_not_json(
        self, mock_sleep: Any, body: bytes
    ) -> None:
        fake = _FakeAsyncTransport(
            [httpx.Response(429, content=body), httpx.Response(200, json={})]
        )
        transport = _AsyncRetryTransport(
            transport=fake,  # type: ignore[arg-type]
            retry_config=RetryConfig(max_retries=2, backoff_factor=2.0, max_wait=0.01),
        )

        response = await transport.handle_async_request(_make_request())
        assert response.status_code == 200
        assert fake.call_count == 2


# ---------------------------------------------------------------------------
# NO_RETRY_AFTER_SEND: transport errors retried only before the request is sent
# ---------------------------------------------------------------------------


class _RaisingTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    def __init__(self, outcomes: list[httpx.TransportError | httpx.Response]) -> None:
        self._outcomes = list(outcomes)
        self.call_count = 0

    def _next(self) -> httpx.Response:
        outcome = self._outcomes[min(self.call_count, len(self._outcomes) - 1)]
        self.call_count += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._next()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return self._next()


def _flagged_request(flagged: bool) -> httpx.Request:
    extensions = {NO_RETRY_AFTER_SEND: True} if flagged else {}
    return httpx.Request("POST", "https://index.example/bulk/imports", extensions=extensions)


_AFTER_SEND = [
    httpx.ReadTimeout("timed out"),
    httpx.WriteTimeout("timed out"),
    httpx.ReadError("reset"),
    httpx.WriteError("broken pipe"),
    httpx.RemoteProtocolError("Server disconnected"),
]
_BEFORE_SEND = [
    httpx.ConnectError("refused"),
    httpx.ConnectTimeout("timed out"),
    httpx.PoolTimeout("no connection"),
]
_CONFIG = RetryConfig(max_retries=3, backoff_factor=0.01, max_wait=0.01)


class TestNoRetryAfterSend:
    @pytest.mark.parametrize("exc", _AFTER_SEND, ids=lambda e: type(e).__name__)
    def test_sync_flagged_request_not_retried_after_send(self, exc: httpx.TransportError) -> None:
        fake = _RaisingTransport([exc])
        transport = _RetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        with pytest.raises(type(exc)):
            transport.handle_request(_flagged_request(True))
        assert fake.call_count == 1

    @pytest.mark.parametrize("exc", _BEFORE_SEND, ids=lambda e: type(e).__name__)
    def test_sync_flagged_request_retried_before_send(self, exc: httpx.TransportError) -> None:
        fake = _RaisingTransport([exc, httpx.Response(200)])
        transport = _RetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        assert transport.handle_request(_flagged_request(True)).status_code == 200
        assert fake.call_count == 2

    @pytest.mark.parametrize("exc", _AFTER_SEND, ids=lambda e: type(e).__name__)
    def test_sync_unflagged_request_still_retried(self, exc: httpx.TransportError) -> None:
        fake = _RaisingTransport([exc, httpx.Response(200)])
        transport = _RetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        assert transport.handle_request(_flagged_request(False)).status_code == 200
        assert fake.call_count == 2

    @pytest.mark.parametrize("status", [429, 503])
    def test_sync_flagged_request_retries_unprocessed_status(self, status: int) -> None:
        fake = _RaisingTransport([httpx.Response(status), httpx.Response(200)])
        transport = _RetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        assert transport.handle_request(_flagged_request(True)).status_code == 200
        assert fake.call_count == 2

    @pytest.mark.parametrize("status", [408, 500, 502, 504])
    def test_sync_flagged_request_returns_status_after_send(self, status: int) -> None:
        fake = _RaisingTransport([httpx.Response(status), httpx.Response(200)])
        transport = _RetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        assert transport.handle_request(_flagged_request(True)).status_code == status
        assert fake.call_count == 1

    @pytest.mark.parametrize("status", [408, 500, 502, 504])
    def test_sync_unflagged_request_still_retries_status(self, status: int) -> None:
        fake = _RaisingTransport([httpx.Response(status), httpx.Response(200)])
        transport = _RetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        assert transport.handle_request(_flagged_request(False)).status_code == 200
        assert fake.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc", _AFTER_SEND, ids=lambda e: type(e).__name__)
    async def test_async_flagged_request_not_retried_after_send(
        self, exc: httpx.TransportError
    ) -> None:
        fake = _RaisingTransport([exc])
        transport = _AsyncRetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        with pytest.raises(type(exc)):
            await transport.handle_async_request(_flagged_request(True))
        assert fake.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc", _BEFORE_SEND, ids=lambda e: type(e).__name__)
    async def test_async_flagged_request_retried_before_send(
        self, exc: httpx.TransportError
    ) -> None:
        fake = _RaisingTransport([exc, httpx.Response(200)])
        transport = _AsyncRetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        response = await transport.handle_async_request(_flagged_request(True))
        assert response.status_code == 200
        assert fake.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc", _AFTER_SEND, ids=lambda e: type(e).__name__)
    async def test_async_unflagged_request_still_retried(self, exc: httpx.TransportError) -> None:
        fake = _RaisingTransport([exc, httpx.Response(200)])
        transport = _AsyncRetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        response = await transport.handle_async_request(_flagged_request(False))
        assert response.status_code == 200
        assert fake.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [429, 503])
    async def test_async_flagged_request_retries_unprocessed_status(self, status: int) -> None:
        fake = _RaisingTransport([httpx.Response(status), httpx.Response(200)])
        transport = _AsyncRetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        response = await transport.handle_async_request(_flagged_request(True))
        assert response.status_code == 200
        assert fake.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [408, 500, 502, 504])
    async def test_async_flagged_request_returns_status_after_send(self, status: int) -> None:
        fake = _RaisingTransport([httpx.Response(status), httpx.Response(200)])
        transport = _AsyncRetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        response = await transport.handle_async_request(_flagged_request(True))
        assert response.status_code == status
        assert fake.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [408, 500, 502, 504])
    async def test_async_unflagged_request_still_retries_status(self, status: int) -> None:
        fake = _RaisingTransport([httpx.Response(status), httpx.Response(200)])
        transport = _AsyncRetryTransport(transport=fake, retry_config=_CONFIG)  # type: ignore[arg-type]
        response = await transport.handle_async_request(_flagged_request(False))
        assert response.status_code == 200
        assert fake.call_count == 2
