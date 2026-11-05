"""``GrpcIndex.close()`` closes the connection, and connection errors say why they failed.

A loopback relay sits between the real Rust channel and the in-process gRPC
harness, so the test sees the client's end of the TCP connection close.
"""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator

import pytest

from pinecone import RetryConfig
from pinecone.errors.exceptions import PineconeConnectionError, PineconeError
from pinecone.grpc import GrpcIndex
from tests.unit.conformance._grpc_harness import VectorServiceHarness

pytest.importorskip("pinecone._grpc", reason="Rust extension not available")


class _Relay:
    def __init__(self, upstream_port: int) -> None:
        self._upstream_port = upstream_port
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self.client_hung_up = threading.Event()
        self.accepted = 0
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            self.accepted += 1
            upstream = socket.create_connection(("127.0.0.1", self._upstream_port))
            threading.Thread(
                target=self._pipe, args=(client, upstream, self.client_hung_up), daemon=True
            ).start()
            threading.Thread(target=self._pipe, args=(upstream, client, None), daemon=True).start()

    @staticmethod
    def _pipe(src: socket.socket, dst: socket.socket, on_eof: threading.Event | None) -> None:
        try:
            while chunk := src.recv(65536):
                dst.sendall(chunk)
        except OSError:
            pass
        if on_eof is not None:
            on_eof.set()
        for sock in (src, dst):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self) -> None:
        self._listener.close()


@pytest.fixture(scope="module")
def harness() -> Iterator[VectorServiceHarness]:
    h = VectorServiceHarness()
    h.start()
    yield h
    h.stop()


@pytest.fixture
def relay(harness: VectorServiceHarness) -> Iterator[_Relay]:
    harness.reset()
    r = _Relay(harness.port)
    yield r
    r.close()


def _describe_stats_response(harness: VectorServiceHarness) -> object:
    return harness.pb2.DescribeIndexStatsResponse(dimension=2, total_vector_count=0)


def test_close_closes_the_connection(harness: VectorServiceHarness, relay: _Relay) -> None:
    harness.respond("DescribeIndexStats", _describe_stats_response(harness))
    idx = GrpcIndex(host=f"127.0.0.1:{relay.port}", api_key="k", secure=False)
    idx.describe_index_stats()
    assert relay.accepted == 1
    assert not relay.client_hung_up.is_set()

    idx.close()

    assert relay.client_hung_up.wait(timeout=10), "connection still open after close()"


def test_calls_after_close_raise_without_reconnecting(
    harness: VectorServiceHarness, relay: _Relay
) -> None:
    harness.respond("DescribeIndexStats", _describe_stats_response(harness))
    idx = GrpcIndex(host=f"127.0.0.1:{relay.port}", api_key="k", secure=False)
    idx.describe_index_stats()
    idx.close()

    with pytest.raises(PineconeError, match="has been closed"):
        idx.query(vector=[0.1, 0.2], top_k=1)
    with pytest.raises(PineconeError, match="has been closed"):
        idx.fetch(ids=["a"])
    assert relay.accepted == 1


def test_connection_error_carries_grpc_status_and_transport_cause() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        unused_port = probe.getsockname()[1]
    idx = GrpcIndex(
        host=f"127.0.0.1:{unused_port}",
        api_key="k",
        secure=False,
        retry_config=RetryConfig(max_retries=0),
    )
    try:
        with pytest.raises(PineconeConnectionError) as info:
            idx.query(vector=[0.1, 0.2], top_k=1)
    finally:
        idx.close()

    assert info.value.grpc_status == "UNAVAILABLE"
    assert isinstance(info.value.__cause__, ConnectionError)
    assert "refused" in str(info.value.__cause__).lower()


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("upsert_async", {"vectors": [("a", [0.1, 0.2])]}),
        ("query_async", {"vector": [0.1, 0.2], "top_k": 1}),
        ("fetch_async", {"ids": ["a"]}),
        ("delete_async", {"ids": ["a"]}),
        ("update_async", {"id": "a", "values": [0.1, 0.2]}),
        (
            "query_namespaces_async",
            {"vector": [0.1, 0.2], "namespaces": ["ns"], "metric": "cosine"},
        ),
    ],
)
def test_async_calls_after_close_raise_pinecone_error(
    relay: _Relay, method: str, kwargs: dict[str, object]
) -> None:
    idx = GrpcIndex(host=f"127.0.0.1:{relay.port}", api_key="k", secure=False)
    idx.close()

    with pytest.raises(PineconeError, match="has been closed"):
        getattr(idx, method)(**kwargs)
    assert relay.accepted == 0
