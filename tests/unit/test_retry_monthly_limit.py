"""A 429 whose reason is MONTHLY_LIMIT_EXCEEDED is never retried.

A per-minute rate limit clears after a backoff; a spent monthly quota does
not clear until it resets, so retrying it only delays the error.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import anyio
import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig, RetryConfig
from pinecone._internal.constants import DATA_PLANE_API_VERSION
from pinecone._internal.http_client import (
    AsyncHTTPClient,
    HTTPClient,
    _AsyncRetryTransport,
    _RetryTransport,
)
from pinecone.errors.exceptions import PineconeConnectionError, PineconeTimeoutError

MONTHLY = {
    "error": {
        "code": "RESOURCE_EXHAUSTED",
        "message": "Monthly embedding limit reached for the current month.",
        "reason": "MONTHLY_LIMIT_EXCEEDED",
    },
    "status": 429,
}
PER_MINUTE = {
    "error": {
        "code": "RESOURCE_EXHAUSTED",
        "message": "Rate limit exceeded; retry after backing off.",
        "reason": "RATE_LIMIT_EXCEEDED",
    },
    "status": 429,
}


class _Fake(httpx.BaseTransport):
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.calls = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


class _AsyncFake(httpx.AsyncBaseTransport):
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://idx.example.invalid/namespaces/ns/documents/upsert")


def _config() -> RetryConfig:
    return RetryConfig(max_retries=3, backoff_factor=0.01, max_wait=0.01)


@patch("pinecone._internal.http_client._retry_sleep")
def test_sync_monthly_limit_429_is_returned_without_retry(mock_sleep: Any) -> None:
    fake = _Fake([httpx.Response(429, json=MONTHLY), httpx.Response(200, json={})])
    transport = _RetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    response = transport.handle_request(_request())

    assert response.status_code == 429
    assert response.json()["error"]["reason"] == "MONTHLY_LIMIT_EXCEEDED"
    assert fake.calls == 1
    assert mock_sleep.call_count == 0


@patch("pinecone._internal.http_client._retry_sleep")
def test_sync_rate_limit_429_is_still_retried(mock_sleep: Any) -> None:
    fake = _Fake([httpx.Response(429, json=PER_MINUTE), httpx.Response(200, json={})])
    transport = _RetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    response = transport.handle_request(_request())

    assert response.status_code == 200
    assert fake.calls == 2


@patch("pinecone._internal.http_client._async_retry_sleep")
async def test_async_monthly_limit_429_is_returned_without_retry(mock_sleep: Any) -> None:
    fake = _AsyncFake([httpx.Response(429, json=MONTHLY), httpx.Response(200, json={})])
    transport = _AsyncRetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    response = await transport.handle_async_request(_request())

    assert response.status_code == 429
    assert fake.calls == 1
    assert mock_sleep.call_count == 0


@patch("pinecone._internal.http_client._async_retry_sleep")
async def test_async_rate_limit_429_is_still_retried(mock_sleep: Any) -> None:
    fake = _AsyncFake([httpx.Response(429, json=PER_MINUTE), httpx.Response(200, json={})])
    transport = _AsyncRetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    response = await transport.handle_async_request(_request())

    assert response.status_code == 200
    assert fake.calls == 2


@patch("pinecone._internal.http_client._retry_sleep")
def test_sync_429_with_a_text_body_is_still_retried(mock_sleep: Any) -> None:
    fake = _Fake([httpx.Response(429, text="Too many requests"), httpx.Response(200, json={})])
    transport = _RetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    assert transport.handle_request(_request()).status_code == 200
    assert fake.calls == 2


class _BrokenStream(httpx.SyncByteStream):
    def __iter__(self) -> Any:
        yield b'{"error": {"code": "RESOURCE_EX'
        raise httpx.RemoteProtocolError("peer closed connection mid-body")


class _AsyncBrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> Any:
        yield b'{"error": {"code": "RESOURCE_EX'
        raise httpx.RemoteProtocolError("peer closed connection mid-body")


class _Pending429Stream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.read_started = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.read_started.set()
        await anyio.sleep_forever()
        yield b""

    async def aclose(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.closed = True


async def test_cancelling_async_429_body_read_closes_response() -> None:
    stream = _Pending429Stream()
    fake = _AsyncFake([httpx.Response(429, stream=stream)])
    transport = _AsyncRetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    async def request() -> None:
        with pytest.raises(asyncio.CancelledError):
            await transport.handle_async_request(_request())

    with anyio.fail_after(5):
        async with anyio.create_task_group() as group:
            group.start_soon(request)
            await stream.read_started.wait()
            group.cancel_scope.cancel()

    assert stream.closed
    assert fake.calls == 1


@patch("pinecone._internal.http_client._retry_sleep")
def test_sync_429_whose_body_breaks_off_is_still_retried(mock_sleep: Any) -> None:
    fake = _Fake([httpx.Response(429, stream=_BrokenStream()), httpx.Response(200, json={})])
    transport = _RetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    assert transport.handle_request(_request()).status_code == 200
    assert fake.calls == 2


@patch("pinecone._internal.http_client._async_retry_sleep")
async def test_async_429_whose_body_breaks_off_is_still_retried(mock_sleep: Any) -> None:
    fake = _AsyncFake(
        [httpx.Response(429, stream=_AsyncBrokenStream()), httpx.Response(200, json={})]
    )
    transport = _AsyncRetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    assert (await transport.handle_async_request(_request())).status_code == 200
    assert fake.calls == 2


@patch("pinecone._internal.http_client._retry_sleep")
def test_sync_429_with_truncated_json_is_still_retried(mock_sleep: Any) -> None:
    truncated = b'{"error": {"reason": "MONTHLY_LIMIT_EXCEEDED"'
    fake = _Fake([httpx.Response(429, content=truncated), httpx.Response(200, json={})])
    transport = _RetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    assert transport.handle_request(_request()).status_code == 200
    assert fake.calls == 2


@patch("pinecone._internal.http_client._async_retry_sleep")
async def test_async_429_with_truncated_json_is_still_retried(mock_sleep: Any) -> None:
    truncated = b'{"error": {"reason": "MONTHLY_LIMIT_EXCEEDED"'
    fake = _AsyncFake([httpx.Response(429, content=truncated), httpx.Response(200, json={})])
    transport = _AsyncRetryTransport(transport=fake, retry_config=_config())  # type: ignore[arg-type]

    assert (await transport.handle_async_request(_request())).status_code == 200
    assert fake.calls == 2


_HOST = "https://idx.example.invalid"


def _broken_429(request: httpx.Request) -> httpx.Response:
    return httpx.Response(429, stream=_BrokenStream())


def _async_broken_429(request: httpx.Request) -> httpx.Response:
    return httpx.Response(429, stream=_AsyncBrokenStream())


@pytest.mark.parametrize("max_retries", [0, 2])
@patch("pinecone._internal.http_client._retry_sleep")
def test_sync_unreadable_429_with_no_retry_left_raises_connection_error(
    mock_sleep: Any, max_retries: int
) -> None:
    config = PineconeConfig(
        api_key="k", host=_HOST, retry_config=RetryConfig(max_retries=max_retries)
    )
    client = HTTPClient(config, api_version=DATA_PLANE_API_VERSION)
    with respx.mock:
        route = respx.post(f"{_HOST}/documents/upsert").mock(side_effect=_broken_429)
        with pytest.raises(PineconeConnectionError) as exc_info:
            client.post("/documents/upsert", json={})
    assert isinstance(exc_info.value.__cause__, httpx.RemoteProtocolError)
    assert f"request to {_HOST}" in str(exc_info.value)
    assert route.call_count == max_retries + 1


@pytest.mark.parametrize("max_retries", [0, 2])
@patch("pinecone._internal.http_client._async_retry_sleep")
async def test_async_unreadable_429_with_no_retry_left_raises_connection_error(
    mock_sleep: Any, max_retries: int
) -> None:
    config = PineconeConfig(
        api_key="k", host=_HOST, retry_config=RetryConfig(max_retries=max_retries)
    )
    client = AsyncHTTPClient(config, api_version=DATA_PLANE_API_VERSION)
    with respx.mock:
        route = respx.post(f"{_HOST}/documents/upsert").mock(side_effect=_async_broken_429)
        with pytest.raises(PineconeConnectionError) as exc_info:
            await client.post("/documents/upsert", json={})
    assert isinstance(exc_info.value.__cause__, httpx.RemoteProtocolError)
    assert f"request to {_HOST}" in str(exc_info.value)
    assert route.call_count == max_retries + 1


class _TimeoutStream(httpx.SyncByteStream):
    def __iter__(self) -> Any:
        yield b'{"error": {"code": "RESOURCE_EX'
        raise httpx.ReadTimeout("timed out")


class _AsyncTimeoutStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> Any:
        yield b'{"error": {"code": "RESOURCE_EX'
        raise httpx.ReadTimeout("")


def test_sync_429_whose_body_times_out_raises_timeout_error_naming_the_host() -> None:
    config = PineconeConfig(api_key="k", host=_HOST, retry_config=RetryConfig(max_retries=0))
    client = HTTPClient(config, api_version=DATA_PLANE_API_VERSION)
    with respx.mock:
        respx.post(f"{_HOST}/documents/upsert").mock(
            side_effect=lambda request: httpx.Response(429, stream=_TimeoutStream())
        )
        with pytest.raises(PineconeTimeoutError) as exc_info:
            client.post("/documents/upsert", json={})
    assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)
    assert f"request to {_HOST}" in str(exc_info.value)


async def test_async_429_whose_body_times_out_raises_timeout_error_naming_the_host() -> None:
    config = PineconeConfig(api_key="k", host=_HOST, retry_config=RetryConfig(max_retries=0))
    client = AsyncHTTPClient(config, api_version=DATA_PLANE_API_VERSION)
    with respx.mock:
        respx.post(f"{_HOST}/documents/upsert").mock(
            side_effect=lambda request: httpx.Response(429, stream=_AsyncTimeoutStream())
        )
        with pytest.raises(PineconeTimeoutError) as exc_info:
            await client.post("/documents/upsert", json={})
    assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)
    assert f"request to {_HOST}" in str(exc_info.value)
