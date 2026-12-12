"""End-to-end check: a batched vector upsert over the server's size limit still lands.

Runs ``Index.upsert`` and ``GrpcIndex.upsert`` with 1536-dimension vectors at
``batch_size=1000`` against a local minicone simulator, through a proxy that
enforces the server's request-size rule. Exits non-zero unless, on both
transports, the SDK reports ``upserted_count`` equal to the input, no failed
items, and the index holds exactly that many vectors.

minicone serves the vector API but does not enforce a request-size limit, so
the proxy in front of it does, the way the server does:

- REST: the server transcodes the JSON body to the gRPC request and checks
  its protobuf-encoded size, so the proxy estimates that size from the JSON.
- gRPC: the server reads the message length from the gRPC frame and rejects
  before decoding, so the proxy checks the raw request bytes.

A request that fits is written to minicone over its REST route in chunks of
``WRITE_CHUNK`` vectors: minicone's HTTP framework caps request bodies at
2 MB, and minicone answers gRPC ``Upsert`` with ``UNIMPLEMENTED``, as the real
data plane does.

Over the limit, both answer the way the server does: 400 / ``INVALID_ARGUMENT``
with the server's message. The rule matches what the server applies: the
request size in whole MiB, rounded down, must not exceed the limit.
Nothing here talks to anything but 127.0.0.1.

Usage::

    python scripts/e2e_upsert_size_split.py --minicone /path/to/minicone

Needs the SDK installed with its gRPC extension (``maturin build``), plus
``grpcio`` and ``httpx``.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import subprocess
import sys
import threading
import time
from concurrent import futures
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import grpc
import httpx

from pinecone.grpc import GrpcIndex
from pinecone.index import Index

MIB = 1 << 20
LIMIT_MB = 2
DIMENSION = 1536
COUNT = 1000
BATCH_SIZE = 1000
API_KEY = "mockkey"
LEGACY_CREATE_API_VERSION = "2026-04"
WRITE_CHUNK = 25


def size_message(actual_mb: int) -> str:
    return (
        f"Request size {actual_mb}MB exceeds the maximum supported size of {LIMIT_MB}MB. "
        "Split the upsert into smaller batches."
    )


def over_limit(encoded_len: int) -> int | None:
    actual = encoded_len // MIB
    return actual if actual > LIMIT_MB else None


def _varint_len(n: int) -> int:
    length = 1
    while n >= 0x80:
        n >>= 7
        length += 1
    return length


def _field_len(payload: int) -> int:
    return 1 + _varint_len(payload) + payload


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, pos
        shift += 7


def _fields(buf: bytes) -> list[tuple[int, bytes]]:
    """The length-delimited fields of a protobuf message, as (field number, bytes)."""
    out = []
    pos = 0
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        if key & 7 != 2:
            raise ValueError(f"unexpected wire type {key & 7} for field {key >> 3}")
        length, pos = _read_varint(buf, pos)
        out.append((key >> 3, buf[pos : pos + length]))
        pos += length
    return out


def decode_upsert_request(buf: bytes) -> tuple[list[dict[str, Any]], str]:
    """The vectors (id and dense values only) and namespace of an ``UpsertRequest``."""
    vecs: list[dict[str, Any]] = []
    namespace = ""
    for number, value in _fields(buf):
        if number == 2:
            namespace = value.decode()
        elif number == 1:
            vec: dict[str, Any] = {"values": []}
            for inner_number, inner in _fields(value):
                if inner_number == 1:
                    vec["id"] = inner.decode()
                elif inner_number == 2:
                    vec["values"] = list(struct.unpack(f"<{len(inner) // 4}f", inner))
                else:
                    raise ValueError(f"unsupported Vector field {inner_number}")
            vecs.append(vec)
    return vecs, namespace


def encode_upsert_response(upserted: int) -> bytes:
    out = bytearray([0x08])
    while upserted >= 0x80:
        out.append((upserted & 0x7F) | 0x80)
        upserted >>= 7
    out.append(upserted)
    return bytes(out)


def write_in_chunks(writer: Index, vecs: list[dict[str, Any]], namespace: str) -> int:
    upserted = 0
    for start in range(0, len(vecs), WRITE_CHUNK):
        chunk = vecs[start : start + WRITE_CHUNK]
        upserted += writer.upsert(vectors=chunk, namespace=namespace).upserted_count
    return upserted


def estimated_proto_len(body: dict[str, Any]) -> int:
    """The protobuf-encoded size of an ``UpsertRequest`` carrying this JSON body."""
    total = _field_len(len(body.get("namespace", "").encode()))
    for vector in body.get("vectors", []):
        inner = _field_len(len(vector["id"].encode()))
        inner += _field_len(4 * len(vector.get("values", [])))
        if vector.get("metadata"):
            inner += _field_len(len(json.dumps(vector["metadata"]).encode()))
        total += _field_len(inner)
    return total


class Tally:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests = 0
        self.rejected = 0

    def count(self, rejected: bool) -> None:
        with self.lock:
            self.requests += 1
            self.rejected += int(rejected)


_HOP_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "accept-encoding",
    "content-encoding",
}


def start_rest_proxy(upstream: str, tally: Tally) -> tuple[ThreadingHTTPServer, str]:
    client = httpx.Client(base_url=upstream, timeout=60)
    writer = Index(host=upstream, api_key=API_KEY)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def _forward(self, body: bytes | None) -> None:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
            resp = client.request(self.command, self.path, headers=headers, content=body)
            self.send_response(resp.status_code)
            for k, v in resp.headers.items():
                if k.lower() not in _HOP_HEADERS:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp.content)))
            self.end_headers()
            self.wfile.write(resp.content)

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path.startswith("/vectors/upsert"):
                actual = over_limit(estimated_proto_len(json.loads(body)))
                tally.count(rejected=actual is not None)
                if actual is not None:
                    payload = json.dumps(
                        {"code": 3, "message": size_message(actual), "details": []}
                    ).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                upsert = json.loads(body)
                upserted = write_in_chunks(writer, upsert["vectors"], upsert.get("namespace", ""))
                payload = json.dumps({"upsertedCount": upserted}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self._forward(body)

        def do_GET(self) -> None:
            self._forward(None)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class _GrpcForwarder(grpc.GenericRpcHandler):
    def __init__(self, upstream: str, writer: Index, tally: Tally) -> None:
        self.writer = writer
        self.channel = grpc.insecure_channel(
            upstream,
            options=[
                ("grpc.max_send_message_length", 64 * MIB),
                ("grpc.max_receive_message_length", 64 * MIB),
            ],
        )
        self.tally = tally

    def service(self, details: grpc.HandlerCallDetails) -> grpc.RpcMethodHandler[bytes, bytes]:
        method = details.method
        metadata = tuple(
            (k, v)
            for k, v in details.invocation_metadata
            if not k.startswith(":") and k not in {"user-agent", "grpc-timeout"}
        )
        forward: grpc.UnaryUnaryMultiCallable[bytes, bytes] = self.channel.unary_unary(method)

        def handle(request: bytes, context: grpc.ServicerContext) -> bytes:
            if method.endswith("/Upsert"):
                actual = over_limit(len(request))
                self.tally.count(rejected=actual is not None)
                if actual is not None:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, size_message(actual))
                vecs, namespace = decode_upsert_request(request)
                return encode_upsert_response(write_in_chunks(self.writer, vecs, namespace))
            return forward(request, metadata=metadata, timeout=60)

        return grpc.unary_unary_rpc_method_handler(handle)


def start_grpc_proxy(upstream: str, writer: Index, tally: Tally) -> tuple[grpc.Server, str]:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=8),
        handlers=[_GrpcForwarder(upstream, writer, tally)],
        options=[("grpc.max_receive_message_length", 64 * MIB)],
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, f"http://127.0.0.1:{port}"


def wait_for(url: str, seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=1).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"{url} did not answer within {seconds}s")


def create_legacy_index(control: str, name: str) -> str:
    resp = httpx.post(
        f"{control}/indexes",
        headers={"Api-Key": API_KEY, "X-Pinecone-Api-Version": LEGACY_CREATE_API_VERSION},
        json={
            "name": name,
            "dimension": DIMENSION,
            "metric": "cosine",
            "vector_type": "dense",
            "spec": {"serverless": {"cloud": "aws", "region": "us-east-1"}},
        },
        timeout=30,
    )
    resp.raise_for_status()
    host: str = resp.json()["host"]
    return host if "://" in host else f"http://{host}"


def vectors(prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(1536)  # noqa: S311 - test data, not security
    return [
        {"id": f"{prefix}-{i}", "values": [rng.uniform(-1, 1) for _ in range(DIMENSION)]}
        for i in range(COUNT)
    ]


def check(label: str, response: Any, tally: Tally, stats_count: int) -> bool:
    ok = (
        response.upserted_count == COUNT
        and not response.failed_items
        and not response.has_errors
        and stats_count == COUNT
        and tally.rejected > 0
    )
    print(
        f"[{label}] upserted_count={response.upserted_count} "
        f"failed_items={len(response.failed_items)} index_count={stats_count} "
        f"upsert_requests={tally.requests} size_rejections={tally.rejected} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def namespace_count(index: Index, namespace: str) -> int:
    stats = index.describe_index_stats()
    summary = stats.namespaces.get(namespace)
    return summary.vector_count if summary is not None else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--minicone", required=True, help="path to the minicone binary")
    parser.add_argument("--port-base", type=int, default=15580)
    args = parser.parse_args()

    control = f"http://127.0.0.1:{args.port_base}"
    sim = subprocess.Popen(
        [args.minicone, "--port-base", str(args.port_base)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for(f"{control}/__sim/config")
        data_plane = create_legacy_index(control, "size-split-e2e")
        direct = Index(host=data_plane, api_key=API_KEY)

        rest_tally = Tally()
        rest_proxy, rest_url = start_rest_proxy(data_plane, rest_tally)
        rest = Index(host=rest_url, api_key=API_KEY)
        response = rest.upsert(
            vectors=vectors("rest"), batch_size=BATCH_SIZE, namespace="rest", show_progress=False
        )
        rest_ok = check("REST", response, rest_tally, namespace_count(direct, "rest"))
        rest.close()
        rest_proxy.shutdown()

        grpc_tally = Tally()
        grpc_proxy, grpc_url = start_grpc_proxy(data_plane.split("://", 1)[1], direct, grpc_tally)
        grpc_index = GrpcIndex(host=grpc_url, api_key=API_KEY, secure=False, grpc_scheme="http")
        response = grpc_index.upsert(
            vectors=vectors("grpc"), batch_size=BATCH_SIZE, namespace="grpc", show_progress=False
        )
        grpc_ok = check("gRPC", response, grpc_tally, namespace_count(direct, "grpc"))
        grpc_index.close()
        grpc_proxy.stop(None)
        direct.close()
        return 0 if rest_ok and grpc_ok else 1
    finally:
        sim.terminate()
        sim.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
