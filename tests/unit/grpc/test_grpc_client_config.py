"""``pc.index(grpc=True)`` carries the client's configuration, as ``pc.index()`` does.

Each setting is checked where it lands: the arguments the gRPC channel is built
with, the config of the REST client behind the records and import methods, and,
where a request goes out, what reaches the wire. ``AsyncPinecone.index`` has no
gRPC variant, so these are sync only.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import certifi
import httpx
import pytest
import respx

from pinecone import Pinecone
from pinecone._internal.config import PineconeConfig
from pinecone.errors.exceptions import PineconeValueError
from pinecone.grpc import GrpcIndex

HOST = "test-index-abc123.svc.pinecone.io"
PLAINTEXT_HOST = "127.0.0.1:8355"
_CHANNEL_TIMEOUT_ARG = 5


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PINECONE_GRPC_SCHEME", "PINECONE_ADDITIONAL_HEADERS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def channel_module() -> Iterator[MagicMock]:
    """Patch in a fake ``pinecone._grpc``, since GrpcChannel is imported lazily."""
    module = MagicMock()
    module.GrpcChannel.return_value = MagicMock()
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        yield module


def _channel_kwargs(module: MagicMock) -> dict[str, Any]:
    return dict(module.GrpcChannel.call_args.kwargs)


def _channel_timeout(module: MagicMock) -> float:
    return float(module.GrpcChannel.call_args.args[_CHANNEL_TIMEOUT_ARG])


def _rest_config(index: Any) -> PineconeConfig:
    config: PineconeConfig = index._http._config
    return config


def _search_route(base: str) -> respx.Route:
    return respx.post(f"{base}/records/namespaces/ns1/search").mock(
        return_value=httpx.Response(200, json={"result": {"hits": []}, "usage": {"read_units": 1}})
    )


def _request_timeout(route: respx.Route) -> float:
    return float(route.calls.last.request.extensions["timeout"]["read"])


class TestAdditionalHeaders:
    def test_reach_the_channel_as_metadata(self, channel_module: MagicMock) -> None:
        pc = Pinecone(api_key="k", additional_headers={"X-Team": "search"})
        pc.index(host=HOST, grpc=True)
        assert _channel_kwargs(channel_module)["additional_metadata"] == [("X-Team", "search")]

    @respx.mock
    def test_reach_the_rest_calls_as_on_the_rest_index(self, channel_module: MagicMock) -> None:
        pc = Pinecone(api_key="k", additional_headers={"X-Team": "search"})
        route = _search_route(f"https://{HOST}")
        pc.index(host=HOST, grpc=True).search(namespace="ns1", top_k=1, inputs={"text": "q"})
        pc.index(host=HOST).search(namespace="ns1", top_k=1, inputs={"text": "q"})
        assert [call.request.headers.get("x-team") for call in route.calls] == ["search"] * 2

    def test_none_configured_sends_no_metadata(self, channel_module: MagicMock) -> None:
        Pinecone(api_key="k").index(host=HOST, grpc=True)
        assert _channel_kwargs(channel_module)["additional_metadata"] is None


class TestTimeout:
    @respx.mock
    def test_explicit_timeout_reaches_channel_and_rest_calls(
        self, channel_module: MagicMock
    ) -> None:
        idx = Pinecone(api_key="k", timeout=7.0).index(host=HOST, grpc=True)
        assert _channel_timeout(channel_module) == 7.0
        assert idx._request_timeout == 7.0
        route = _search_route(f"https://{HOST}")
        idx.search(namespace="ns1", top_k=1, inputs={"text": "q"})
        assert _request_timeout(route) == 7.0

    def test_explicit_thirty_is_forwarded_too(self, channel_module: MagicMock) -> None:
        """An explicit value equal to the client default is still the caller's choice."""
        idx = Pinecone(api_key="k", timeout=30.0).index(host=HOST, grpc=True)
        assert _channel_timeout(channel_module) == 30.0
        assert _rest_config(idx).timeout == 30.0

    @respx.mock
    def test_unset_timeout_keeps_the_grpc_default(self, channel_module: MagicMock) -> None:
        pc = Pinecone(api_key="k")
        idx = pc.index(host=HOST, grpc=True)
        assert _channel_timeout(channel_module) == 20.0
        assert idx._request_timeout == 20.0
        route = _search_route(f"https://{HOST}")
        idx.search(namespace="ns1", top_k=1, inputs={"text": "q"})
        assert _request_timeout(route) == 20.0
        assert pc.config.timeout == 30.0
        assert type(pc.config.timeout) is float


class TestTls:
    def test_ssl_verify_false_reaches_rest_calls_only(self, channel_module: MagicMock) -> None:
        idx = Pinecone(api_key="k", ssl_verify=False).index(host=HOST, grpc=True)
        assert _rest_config(idx).ssl_verify is False
        assert channel_module.GrpcChannel.call_args.args[4] is True
        assert _channel_kwargs(channel_module)["ca_certs_pem"] is None

    def test_ca_bundle_file_reaches_channel_and_rest_calls(self, channel_module: MagicMock) -> None:
        bundle = certifi.where()
        idx = Pinecone(api_key="k", ssl_ca_certs=bundle).index(host=HOST, grpc=True)
        assert _channel_kwargs(channel_module)["ca_certs_pem"] == Path(bundle).read_bytes()
        assert _rest_config(idx).ssl_ca_certs == bundle

    def test_ca_bundle_directory_is_read_file_by_file(
        self, channel_module: MagicMock, tmp_path: Path
    ) -> None:
        shutil.copy(certifi.where(), tmp_path / "corp-root.pem")
        (tmp_path / "README").write_text("not a certificate")
        Pinecone(api_key="k", ssl_ca_certs=str(tmp_path)).index(host=HOST, grpc=True)
        pem = _channel_kwargs(channel_module)["ca_certs_pem"]
        assert pem == Path(certifi.where()).read_bytes()

    def test_bundle_without_certificates_is_refused(
        self, channel_module: MagicMock, tmp_path: Path
    ) -> None:
        empty = tmp_path / "empty.pem"
        empty.write_text("nothing here")
        with pytest.raises(PineconeValueError, match="holds no PEM certificate"):
            GrpcIndex(
                host=HOST,
                api_key="k",
                _client_config=PineconeConfig(api_key="k", ssl_ca_certs=str(empty)),
            )


class TestProxyAndPool:
    def test_proxy_settings_reach_channel_and_rest_calls(self, channel_module: MagicMock) -> None:
        pc = Pinecone(
            api_key="k",
            proxy_url="http://proxy.internal:3128",
            proxy_headers={"X-Proxy-Team": "search"},
        )
        idx = pc.index(host=HOST, grpc=True)
        kwargs = _channel_kwargs(channel_module)
        assert kwargs["proxy_url"] == "http://proxy.internal:3128"
        assert kwargs["proxy_headers"] == [("X-Proxy-Team", "search")]
        config = _rest_config(idx)
        assert config.proxy_url == "http://proxy.internal:3128"
        assert config.proxy_headers == {"X-Proxy-Team": "search"}

    def test_pool_size_reaches_rest_calls(self, channel_module: MagicMock) -> None:
        idx = Pinecone(api_key="k", connection_pool_maxsize=3).index(host=HOST, grpc=True)
        assert _rest_config(idx).connection_pool_maxsize == 3


class TestParityWithRestIndex:
    def test_rest_calls_get_the_rest_index_config(self, channel_module: MagicMock) -> None:
        pc = Pinecone(
            api_key="k",
            additional_headers={"X-Team": "search"},
            timeout=7.0,
            proxy_url="http://proxy.internal:3128",
            proxy_headers={"X-Proxy-Team": "search"},
            ssl_ca_certs=certifi.where(),
            ssl_verify=False,
            connection_pool_maxsize=3,
        )
        rest = _rest_config(pc.index(host=HOST))
        grpc = _rest_config(pc.index(host=HOST, grpc=True))
        fields = (
            "host",
            "timeout",
            "additional_headers",
            "proxy_url",
            "proxy_headers",
            "ssl_ca_certs",
            "ssl_verify",
            "connection_pool_maxsize",
        )
        assert {f: getattr(grpc, f) for f in fields} == {f: getattr(rest, f) for f in fields}


class TestSchemeOnRestCalls:
    @pytest.mark.filterwarnings("ignore:The gRPC data plane is configured:RuntimeWarning")
    @respx.mock
    def test_http_scheme_reaches_rest_calls(self, channel_module: MagicMock) -> None:
        idx = Pinecone(api_key="k", grpc_scheme="http").index(host=PLAINTEXT_HOST, grpc=True)
        assert idx.host == f"http://{PLAINTEXT_HOST}"
        assert channel_module.GrpcChannel.call_args.args[0] == f"http://{PLAINTEXT_HOST}"
        route = respx.get(f"http://{PLAINTEXT_HOST}/bulk/imports/101").mock(
            return_value=httpx.Response(
                200,
                json={"id": "101", "uri": "s3://b/", "status": "Pending", "createdAt": "2025"},
            )
        )
        idx.describe_import(id="101")
        assert route.called

    @pytest.mark.filterwarnings("ignore:The gRPC data plane is configured:RuntimeWarning")
    def test_http_scheme_from_env_reaches_rest_calls(
        self, channel_module: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PINECONE_GRPC_SCHEME", "http")
        idx = Pinecone(api_key="k").index(host=PLAINTEXT_HOST, grpc=True)
        assert _rest_config(idx).host == f"http://{PLAINTEXT_HOST}"

    @pytest.mark.filterwarnings("ignore:The gRPC data plane is configured:RuntimeWarning")
    @pytest.mark.parametrize(
        ("host", "expected"),
        [
            ("localhost", "http://localhost:443"),
            ("http://localhost", "http://localhost:443"),
            ("localhost:5081", "http://localhost:5081"),
        ],
    )
    def test_rest_calls_dial_the_port_the_channel_dials(
        self, channel_module: MagicMock, host: str, expected: str
    ) -> None:
        """The channel appends :443 to a port-less endpoint; http alone would mean 80."""
        idx = Pinecone(api_key="k", grpc_scheme="http").index(host=host, grpc=True)
        assert idx.host == expected
        assert _rest_config(idx).host == expected

    def test_https_scheme_adds_no_port(self, channel_module: MagicMock) -> None:
        idx = Pinecone(api_key="k", grpc_scheme="https").index(host=HOST, grpc=True)
        assert idx.host == f"https://{HOST}"

    def test_unset_scheme_keeps_https(self, channel_module: MagicMock) -> None:
        idx = Pinecone(api_key="k").index(host=HOST, grpc=True)
        assert idx.host == f"https://{HOST}"
        assert _rest_config(idx).host == f"https://{HOST}"


class TestDirectConstruction:
    def test_defaults_are_unchanged(self, channel_module: MagicMock) -> None:
        idx = GrpcIndex(host=HOST, api_key="k")
        kwargs = _channel_kwargs(channel_module)
        assert kwargs["additional_metadata"] is None
        assert kwargs["ca_certs_pem"] is None
        assert kwargs["proxy_headers"] is None
        assert _channel_timeout(channel_module) == 20.0
        config = _rest_config(idx)
        assert config.ssl_verify is True
        assert config.additional_headers == {}
        assert config.timeout == 20.0


class TestRealChannel:
    """The compiled channel accepts what the SDK now hands it."""

    def test_accepts_headers_bundle_and_proxy_headers(self) -> None:
        pc = Pinecone(
            api_key="k",
            additional_headers={"X-Team": "search"},
            proxy_url="http://proxy.internal:3128",
            proxy_headers={"X-Proxy-Team": "search"},
            ssl_ca_certs=certifi.where(),
        )
        with pc.index(host=HOST, grpc=True) as idx:
            assert idx.host == f"https://{HOST}"

    def test_bin_header_is_accepted_as_binary_metadata(self) -> None:
        pc = Pinecone(api_key="k", additional_headers={"x-trace-bin": "v"})
        with pc.index(host=HOST, grpc=True) as idx:
            assert idx.host == f"https://{HOST}"
