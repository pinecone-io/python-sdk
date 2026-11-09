"""Explicit REST retry settings apply without changing defaults or callbacks."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from pinecone import RetryConfig
from pinecone.errors import ServiceError

_MOCK_GRPC_MODULE_PATH = "pinecone._grpc"


@pytest.fixture(autouse=True)
def _fresh_retry_budget() -> Iterator[None]:
    """The retry budget is process-global and suppresses retries once a host
    has failed enough, so a test that drives failures must not inherit or
    leave a spent bucket."""
    from pinecone._internal.http_client import get_budget_registry

    get_budget_registry()._reset()
    yield
    get_budget_registry()._reset()


def _grpc_index(host: str, **kwargs: Any) -> Any:
    from pinecone.grpc import GrpcIndex

    mock_module = MagicMock()
    mock_module.GrpcChannel.return_value = MagicMock()
    with patch.dict("sys.modules", {_MOCK_GRPC_MODULE_PATH: mock_module}):
        return GrpcIndex(host=host, api_key="test-key", **kwargs)


def _rest_retry_config(index: Any) -> RetryConfig:
    """The policy the REST retry loop will actually read, rather than the
    config object it was built from."""
    config: RetryConfig = index._http._client._transport._config
    return config


def test_explicit_retry_config_reaches_the_rest_transport() -> None:
    config = RetryConfig(max_retries=20, backoff_factor=0.5, max_wait=11.0)
    idx = _grpc_index("https://retry-explicit.svc.pinecone.io", retry_config=config)

    resolved = _rest_retry_config(idx)
    assert resolved.max_retries == 20
    assert resolved.backoff_factor == 0.5
    assert resolved.max_wait == 11.0


def test_retryable_status_codes_reach_the_rest_transport() -> None:
    """Ignored on the gRPC channel, which retries gRPC codes; the REST half
    is the one place the field can mean anything."""
    config = RetryConfig(max_retries=1, retryable_status_codes=frozenset({418}))
    idx = _grpc_index("https://retry-codes.svc.pinecone.io", retry_config=config)

    assert _rest_retry_config(idx).retryable_status_codes == frozenset({418})


def test_client_level_retry_config_reaches_the_rest_transport() -> None:
    from pinecone import Pinecone

    host = "retry-via-client.svc.pinecone.io"
    pc = Pinecone(api_key="test-key", retry_config=RetryConfig(max_retries=20))
    mock_module = MagicMock()
    mock_module.GrpcChannel.return_value = MagicMock()
    with (
        patch.dict("sys.modules", {_MOCK_GRPC_MODULE_PATH: mock_module}),
        patch.object(pc, "_resolve_index_host", return_value=host),
    ):
        idx = pc.index(host=host, grpc=True)

    assert _rest_retry_config(idx).max_retries == 20


def test_search_retries_to_the_configured_budget() -> None:
    """The end of the wiring: a retryable status on a REST-backed method is
    attempted max_retries + 1 times, not RetryConfig()'s four."""
    idx = _grpc_index(
        "https://retry-search.svc.pinecone.io",
        retry_config=RetryConfig(max_retries=6, backoff_factor=0.0, max_wait=0.0),
    )

    attempts: list[httpx.Request] = []

    def _always_unavailable(self: Any, request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(503, json={"message": "unavailable"}, request=request)

    with patch.object(httpx.HTTPTransport, "handle_request", _always_unavailable):
        with pytest.raises(ServiceError):
            idx.search(namespace="ns", top_k=3, inputs={"text": "hello"})

    assert len(attempts) == 7
    assert all(str(request.url).endswith("/records/namespaces/ns/search") for request in attempts)


@pytest.mark.parametrize("via_root", [False, True])
@pytest.mark.parametrize(
    "mode,attempts,grpc_retries",
    [
        ("omitted", 4, 5),
        ("none", 4, 5),
        ("defaults", 4, 3),
        ("zero", 1, 0),
        ("one", 2, 1),
    ],
)
def test_retry_policy_compatibility(via_root, mode, attempts, grpc_retries):
    from pinecone import Pinecone

    options: dict[str, Any] = (
        {}
        if mode == "omitted"
        else {
            "retry_config": {
                "none": None,
                "defaults": RetryConfig(),
                "zero": RetryConfig(max_retries=0),
                "one": RetryConfig(max_retries=1),
            }[mode]
        }
    )
    module = MagicMock()
    requests = []

    def unavailable(self, request):
        requests.append(request)
        return httpx.Response(503, json={}, request=request)

    with (
        patch.dict("sys.modules", {_MOCK_GRPC_MODULE_PATH: module}),
        patch.object(httpx.HTTPTransport, "handle_request", unavailable),
        patch("pinecone._internal.http_client._retry_sleep"),
    ):
        pc = Pinecone(api_key="test-key", **options) if via_root else None
        from pinecone.grpc import GrpcIndex

        idx = (
            pc.index(host="policy.test", grpc=True)
            if pc
            else GrpcIndex(host="policy.test", api_key="test-key", **options)
        )
        try:
            rest = _rest_retry_config(idx)
            assert rest.max_retries == attempts - 1
            assert rest.backoff_factor == 0.25
            assert rest.max_wait == 60
            channel_options = module.GrpcChannel.call_args.kwargs
            assert channel_options["max_retries"] == grpc_retries
            assert channel_options["backoff_factor_s"] == (
                0.1 if mode in ("omitted", "none") else 0.25
            )
            with pytest.raises(ServiceError):
                idx.search(namespace="ns", top_k=1, inputs={"text": "q"})
            assert len(requests) == attempts
        finally:
            idx.close()
            if pc is not None:
                pc.close()


@pytest.mark.parametrize("explicit_callback", [False, True])
def test_direct_callback_precedence_and_rest_gate_preserved(explicit_callback):
    from pinecone.grpc import GrpcIndex

    config_callback, direct_callback, gate_callback = MagicMock(), MagicMock(), MagicMock()
    config = RetryConfig(max_retries=0, on_throttle=config_callback)
    module = MagicMock()
    with (
        patch.dict("sys.modules", {_MOCK_GRPC_MODULE_PATH: module}),
        patch("pinecone._internal.bulk.registry.GateRegistry.report_throttled", gate_callback),
        patch.object(
            httpx.HTTPTransport,
            "handle_request",
            lambda self, req: httpx.Response(503, json={}, request=req),
        ),
    ):
        idx = GrpcIndex(
            host="callback.test",
            api_key="test-key",
            retry_config=config,
            on_throttle=direct_callback if explicit_callback else None,
        )
        try:
            assert _rest_retry_config(idx).on_throttle is None
            config_keeps_callback = config.on_throttle is config_callback
            assert config_keeps_callback
            with pytest.raises(ServiceError):
                idx.search(namespace="ns", top_k=1, inputs={"text": "q"})
            config_callback.assert_not_called()
            direct_callback.assert_not_called()
            gate_callback.assert_called_once()
            module.GrpcChannel.call_args.kwargs["on_throttle"]("callback.test")
            (direct_callback if explicit_callback else config_callback).assert_called_once_with(
                "callback.test"
            )
            (config_callback if explicit_callback else direct_callback).assert_not_called()
            assert gate_callback.call_count == 2
        finally:
            idx.close()


@pytest.mark.parametrize("mode", ["omitted", "none", "explicit"])
def test_root_adaptive_callback_delivery_is_unchanged(mode):
    from pinecone import Pinecone

    callback = MagicMock()
    options: dict[str, Any] = (
        {}
        if mode == "omitted"
        else {
            "retry_config": None
            if mode == "none"
            else RetryConfig(max_retries=0, on_throttle=callback)
        }
    )
    module = MagicMock()
    with (
        patch.dict("sys.modules", {_MOCK_GRPC_MODULE_PATH: module}),
        patch("pinecone._internal.adaptive._AdaptiveLimiterRegistry.report_throttled") as limiter,
        patch("pinecone._internal.http_client._retry_sleep"),
        patch.object(
            httpx.HTTPTransport,
            "handle_request",
            lambda self, req: httpx.Response(503, json={}, request=req),
        ),
        Pinecone(api_key="test-key", **options) as pc,
    ):
        idx = pc.index(host="root-callback.test", grpc=True)
        try:
            with pytest.raises(ServiceError):
                idx.search(namespace="ns", top_k=1, inputs={"text": "q"})
            limiter.assert_not_called()
            callback.assert_not_called()
            module.GrpcChannel.call_args.kwargs["on_throttle"]("root-callback.test")
            limiter.assert_called_once_with("root-callback.test")
            # Pinecone already owns the channel hook; this PR does not change
            # its precedence or expose that internal hook to the REST client.
            callback.assert_not_called()
        finally:
            idx.close()
