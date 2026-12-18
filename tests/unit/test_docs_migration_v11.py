"""Executes the code blocks in ``docs/migration/v11-migration.md``.

The blocks are read out of the page and run in order in one namespace, the way
the page tells a reader to run them, against a stubbed control plane, data plane,
admin API, and gRPC channel. A top-level statement followed by a
``# SomeError: message`` comment must raise that exception (or emit that warning)
with a message starting with the comment's text; every other statement must run
without raising.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx

import pinecone
from pinecone._internal import incompatible_warning
from tests.factories import make_index_response

# The page's list calls warn again after pytest.warns changes the filters.
pytestmark = pytest.mark.filterwarnings("ignore::pinecone.IncompatibleResourceWarning")

GUIDE = Path(__file__).resolve().parents[2] / "docs/migration/v11-migration.md"
EXPECTED = re.compile(r"# (\w+(?:Error|Warning)): (.*)")

CONTROL = "https://api.pinecone.io"
AUTOSCALED = make_index_response(
    name="support-tickets",
    read_capacity={
        "mode": "Dedicated",
        "dedicated": {
            "node_type": "b1",
            "shards": 1,
            "scaling": "Auto",
            "auto": {"min_replicas": 1, "max_replicas": 3},
        },
        "status": {"state": "Ready", "current_shards": 1, "current_replicas": 2},
    },
)
MANUAL = make_index_response(
    name="product-search",
    read_capacity={
        "mode": "Dedicated",
        "dedicated": {
            "node_type": "b1",
            "shards": 2,
            "scaling": "Manual",
            "manual": {"replicas": 1},
        },
        "status": {"state": "Ready", "current_shards": 2, "current_replicas": 1},
    },
)
UNKNOWN_MODE = make_index_response(
    name="archive-search",
    read_capacity={"mode": "Elastic", "status": {"state": "Ready"}},
)
LEGACY = make_index_response(
    name="article-search",
    host="article-search-abc1234.svc.us-east1-gcp.pinecone.io",
    schema={"fields": {"_values": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}},
)
DOCS = make_index_response(
    name="docs",
    schema={
        "fields": {
            "body": {
                "type": "semantic_text",
                "model": "llama-text-embed-v2",
                "metric": "cosine",
                "dimension": 1024,
            }
        }
    },
)
INDEXES = {
    "indexes": [AUTOSCALED, MANUAL, UNKNOWN_MODE],
    "incompatible_indexes": [
        {
            "name": "docs-v2",
            "minimum_api_version": "2027-04",
            "preview_api_version": None,
            "message": "docs-v2 uses features that API version 2026-10 can't represent.",
        }
    ],
}
INCOMPATIBLE_412 = {
    "error": {
        "code": "FAILED_PRECONDITION",
        "reason": "RESOURCE_INCOMPATIBLE_WITH_API_VERSION",
        "message": "Index docs-v2 uses features that API version 2026-10 can't represent.",
    },
    "status": 412,
}
DELETION_PROTECTION_400 = {
    "error": {
        "code": "INVALID_ARGUMENT",
        "message": "deletion_protection must be 'enabled' or 'disabled'.",
    },
    "status": 400,
}
API_KEY = {"id": "key-abc123", "project_id": "proj-1", "roles": ["ProjectEditor", "IndexAuditor"]}
DATA = f"https://{MANUAL['host']}"
ORGANIZATION = {
    "id": "org-abc123",
    "name": "Acme Corp",
    "plan": "standard",
    "payment_status": "active",
    "created_at": "2026-01-01T00:00:00Z",
    "support_tier": "developer",
}
ABORTED = {
    "error": {"code": "ABORTED", "message": "A read capacity change is already being applied."},
    "status": 409,
}
NOT_FOUND = {
    "error": {"code": "NOT_FOUND", "message": "Index 'retired-index' not found."},
    "status": 404,
}
MODEL = {
    "model": "llama-text-embed-v2",
    "short_description": "A dense text embedding model.",
    "type": "embed",
    "vector_type": "dense",
    "supported_parameters": [],
    "modalities": ["text"],
    "supported_on": ["standalone_inference", "integrated_index", "document_index"],
}
UNKNOWN_CLAUSE_KEY = {
    "error": {
        "code": "INVALID_ARGUMENT",
        "message": "score_by[0]: 'boost' is not a key of a 'score_by' clause.",
    },
    "status": 400,
}
CONFLICTS_BEFORE_SUCCESS = 2
GRPC_TIMEOUT_ARG = 5


def _blocks() -> list[str]:
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(), re.DOTALL)
    assert blocks, f"no python blocks found in {GUIDE}"
    return [_dedent(block) for block in blocks]


def _dedent(block: str) -> str:
    lines = block.splitlines()
    indent = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
    return "\n".join(line[indent:] for line in lines) + "\n"


BLOCKS = _blocks()


def _create_for_model(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body["name"] == "docs":
        return httpx.Response(
            409,
            json={
                "error": {"code": "ALREADY_EXISTS", "message": "Resource docs already exists"},
                "status": 409,
            },
        )
    if "dimension" in body["embed"]:
        return httpx.Response(
            400,
            json={
                "error": {"code": "INVALID_ARGUMENT", "message": "Invalid dimension 0."},
                "status": 400,
            },
        )
    return httpx.Response(201, json=DOCS)


def _data_plane(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/documents/search") and any(
        "boost" in clause for clause in json.loads(request.content)["score_by"]
    ):
        return httpx.Response(400, json=UNKNOWN_CLAUSE_KEY)
    if path.endswith("/documents/search"):
        match = {"_id": "sku-1", "_score": 0.92, "title": "Trail runner"}
        return httpx.Response(
            200, json={"matches": [match], "namespace": "products", "usage": {"read_units": 1}}
        )
    if path.endswith("/documents/upsert"):
        documents = json.loads(request.content)["documents"]
        missing = [doc["_id"] for doc in documents if "embedding" not in doc]
        if missing:
            message = f"Document with id {missing[0]} is missing required schema field 'embedding'"
            return httpx.Response(
                400, json={"error": {"code": "INVALID_ARGUMENT", "message": message}, "status": 400}
            )
        return httpx.Response(202, json={"upserted_count": len(documents)})
    if path.endswith("/documents/update"):
        return httpx.Response(200, json={"matched_records": 1})
    if path.endswith("/documents/fetch"):
        return httpx.Response(
            200, json={"documents": {}, "namespace": "products", "usage": {"read_units": 1}}
        )
    if path == "/namespaces" and request.method == "GET":
        return httpx.Response(
            200,
            json={
                "namespaces": [{"name": "products", "record_count": 3}],
                "pagination": {"next": ""},
            },
        )
    if path == "/namespaces" and request.method == "POST":
        return httpx.Response(200, json={"name": json.loads(request.content)["name"]})
    if path.startswith("/namespaces/") and request.method == "GET":
        return httpx.Response(200, json={"name": path.rsplit("/", 1)[1], "record_count": 3})
    if path.startswith("/namespaces/") and request.method == "DELETE":
        return httpx.Response(202)
    raise AssertionError(f"the page reached an unstubbed data-plane route: {request.url}")


class _ConfigureSupportTickets:
    def __init__(self) -> None:
        self.conflicts = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        manual = body.get("read_capacity", {}).get("dedicated", {}).get("manual", {})
        if manual.get("replicas") == 2 and self.conflicts < CONFLICTS_BEFORE_SUCCESS:
            self.conflicts += 1
            return httpx.Response(409, json=ABORTED)
        return httpx.Response(200, json=AUTOSCALED)


def _configure_product_search(request: httpx.Request) -> httpx.Response:
    if "deletion_protection" in json.loads(request.content):
        return httpx.Response(400, json=DELETION_PROTECTION_400)
    return httpx.Response(200, json=MANUAL)


@pytest.fixture(autouse=True)
def _fresh_incompatible_warning() -> Iterator[None]:
    incompatible_warning._warned.clear()
    yield
    incompatible_warning._warned.clear()


@pytest.fixture
def grpc_channel(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Patch in a fake ``pinecone._grpc``, since GrpcChannel is imported lazily."""
    module = MagicMock()
    channel = module.GrpcChannel.return_value
    channel.query.return_value = {"matches": [], "namespace": ""}
    channel.upsert.side_effect = pinecone.ConflictError(
        "A concurrent write to vec-1 is in progress.", code="ABORTED"
    )
    monkeypatch.setitem(sys.modules, "pinecone._grpc", module)
    return module


@pytest.fixture
def stubs(grpc_channel: MagicMock, monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    monkeypatch.delenv("PINECONE_GRPC_SCHEME", raising=False)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{CONTROL}/indexes/support-tickets").mock(
            return_value=httpx.Response(200, json=AUTOSCALED)
        )
        router.patch(f"{CONTROL}/indexes/support-tickets", name="configure-autoscaled").mock(
            side_effect=_ConfigureSupportTickets()
        )
        router.get(f"{CONTROL}/indexes/product-search").mock(
            return_value=httpx.Response(200, json=MANUAL)
        )
        router.patch(f"{CONTROL}/indexes/product-search", name="configure-manual").mock(
            side_effect=_configure_product_search
        )
        router.get(f"{CONTROL}/indexes").mock(return_value=httpx.Response(200, json=INDEXES))
        router.get(f"{CONTROL}/indexes/article-search").mock(
            return_value=httpx.Response(200, json=LEGACY)
        )
        router.get(f"{CONTROL}/indexes/docs-v2").mock(
            return_value=httpx.Response(412, json=INCOMPATIBLE_412)
        )
        router.patch(f"{CONTROL}/indexes/docs", name="configure-docs").mock(
            return_value=httpx.Response(200, json=DOCS)
        )
        router.get(f"{CONTROL}/admin/api-keys/key-abc123").mock(
            return_value=httpx.Response(200, json=API_KEY)
        )
        router.get(f"{CONTROL}/indexes/retired-index").mock(
            return_value=httpx.Response(404, json=NOT_FOUND)
        )
        router.get(f"{CONTROL}/indexes/archive-search").mock(
            return_value=httpx.Response(200, json=UNKNOWN_MODE)
        )
        router.post(f"{CONTROL}/indexes/create-for-model", name="create-for-model").mock(
            side_effect=_create_for_model
        )
        router.get(f"{CONTROL}/indexes/docs").mock(return_value=httpx.Response(200, json=DOCS))
        router.post("https://login.pinecone.io/oauth/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": "token", "token_type": "Bearer", "expires_in": 3600}
            )
        )
        router.get(f"{CONTROL}/admin/organizations/org-abc123").mock(
            return_value=httpx.Response(200, json=ORGANIZATION)
        )
        router.get(f"{CONTROL}/models/llama-text-embed-v2").mock(
            return_value=httpx.Response(200, json=MODEL)
        )
        router.route(url__startswith=DATA).mock(side_effect=_data_plane)
        yield router


def _expectation(lines: list[str], stmt: ast.stmt) -> tuple[type[BaseException], str] | None:
    end = stmt.end_lineno or stmt.lineno
    following = lines[end] if end < len(lines) else ""
    match = EXPECTED.fullmatch(following.strip())
    if match is None:
        return None
    name, message = match.groups()
    cls = getattr(pinecone, name, None) or getattr(builtins, name)
    return cls, message


def _run_block(source: str, namespace: dict[str, Any]) -> int:
    lines = source.splitlines()
    checked = 0
    for stmt in ast.parse(source).body:
        code = compile(ast.Module(body=[stmt], type_ignores=[]), str(GUIDE), "exec")
        expected = _expectation(lines, stmt)
        if expected is None:
            exec(code, namespace)  # noqa: S102
            continue
        cls, message = expected
        if issubclass(cls, Warning):
            with pytest.warns(cls) as record:
                exec(code, namespace)  # noqa: S102
            assert any(str(w.message).startswith(message) for w in record), (
                f"no {cls.__name__} starting {message!r}"
            )
        else:
            with pytest.raises(cls) as excinfo:
                exec(code, namespace)  # noqa: S102
            assert str(excinfo.value).startswith(message), str(excinfo.value)
        checked += 1
    return checked


def _run_page(namespace: dict[str, Any]) -> int:
    return sum(_run_block(source, namespace) for source in BLOCKS)


def test_every_block_runs_in_order_as_the_page_says(stubs: respx.MockRouter) -> None:
    checked = _run_page({})
    assert checked == sum(
        1 for source in BLOCKS for line in source.splitlines() if EXPECTED.fullmatch(line.strip())
    ), "an expected-error comment was not attached to the statement before it"


def test_both_shard_shapes_send_the_same_request(stubs: respx.MockRouter) -> None:
    _run_page({})
    bodies = [
        body
        for call in stubs["configure-manual"].calls
        if "read_capacity" in (body := json.loads(call.request.content))
    ]
    assert len(bodies) == 2
    assert bodies[0] == bodies[1]
    assert bodies[0]["read_capacity"]["dedicated"]["shards"] == 2
    assert "shards" not in bodies[0]["read_capacity"]["dedicated"]["manual"]


def test_the_retry_loop_gets_through_after_the_conflicts(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    statuses = [call.response.status_code for call in stubs["configure-autoscaled"].calls]
    assert statuses[-3:] == [409, 409, 200]
    assert namespace["attempt"] == 1


def test_the_retry_loop_raises_once_its_attempts_run_out(
    stubs: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys.modules[__name__], "CONFLICTS_BEFORE_SUCCESS", 100)
    with pytest.raises(pinecone.ConflictError):
        _run_page({})
    statuses = [call.response.status_code for call in stubs["configure-autoscaled"].calls]
    assert statuses[-5:] == [409] * 5


def test_the_namespace_count_falls_back_when_not_reported(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["page"].total_count is None
    assert namespace["count"] == 1


def test_an_unknown_read_capacity_mode_reads_as_none(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["rc"] is None
    assert namespace["mode"] == "unknown"
    assert "archive-search" in namespace["names"]


def test_the_index_count_includes_the_incompatible_index(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["index_count"] == len(INDEXES["indexes"]) + 1
    assert [entry.name for entry in namespace["indexes"].incompatible] == ["docs-v2"]


def test_the_deprecated_vector_fields_read_the_semantic_text_field(
    stubs: respx.MockRouter,
) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["dimension"] == 1024
    docs = namespace["docs"]
    assert (docs.dimension, docs.metric, docs.vector_type) == (1024, "cosine", "dense")


def test_the_semantic_text_guard_sends_no_patch(stubs: respx.MockRouter) -> None:
    _run_page({})
    assert stubs["configure-docs"].call_count == 0


def test_an_unlisted_deletion_protection_reaches_the_server(stubs: respx.MockRouter) -> None:
    _run_page({})
    sent = [json.loads(call.request.content) for call in stubs["configure-manual"].calls]
    assert {"deletion_protection": "on"} in sent


def test_the_paging_loop_stops_on_an_empty_next_token(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["namespace_names"] == ["products"]
    assert namespace["token"] is None


def test_the_deprecated_modality_and_modalities_agree(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["info"].modality == "text"
    assert namespace["accepts_text"] is True


def test_an_unknown_api_key_role_stays_a_string(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["roles"] == ["ProjectEditor", "IndexAuditor"]
    assert namespace["key"].roles[0] is pinecone.APIKeyRole.PROJECT_EDITOR


def test_create_for_model_without_the_rejected_key_creates_the_index(
    stubs: respx.MockRouter,
) -> None:
    _run_page({})
    calls = stubs["create-for-model"].calls
    assert [call.response.status_code for call in calls] == [400, 201]
    assert "dimension" not in json.loads(calls[-1].request.content)["embed"]


def test_reason_no_longer_holds_the_http_phrase(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["phrase"] == "Not Found"
    assert namespace["server_reason"] is None


def test_a_grpc_conflict_reaches_the_api_error_handler(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    outcomes: list[str] = []
    for source in BLOCKS:
        _run_block(source, namespace)
        if "outcome" in namespace and namespace["outcome"] not in outcomes:
            outcomes.append(namespace["outcome"])
    assert outcomes == ["rejected with HTTP 409", "ABORTED: retry the write"]


def test_only_the_lowercase_organization_value_matches(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    assert namespace["on_standard"] is True
    assert namespace["past_due"] is False


def test_the_grpc_index_takes_the_client_timeout_unless_the_call_sets_one(
    stubs: respx.MockRouter, grpc_channel: MagicMock
) -> None:
    namespace: dict[str, Any] = {}
    _run_page(namespace)
    channel_timeouts = [
        call.args[GRPC_TIMEOUT_ARG] for call in grpc_channel.GrpcChannel.call_args_list
    ]
    assert channel_timeouts[-3:-1] == [5.0, 20.0]
    grpc_hosts = [call.args[0] for call in grpc_channel.GrpcChannel.call_args_list[-3:-1]]
    assert all("article-search" in host for host in grpc_hosts), grpc_hosts
    assert namespace["local"].host == "http://localhost:5081"


def test_an_argument_error_reaches_pinecone_error_and_type_error(
    stubs: respx.MockRouter,
) -> None:
    namespace: dict[str, Any] = {}
    verdicts: list[str] = []
    for source in BLOCKS:
        _run_block(source, namespace)
        if "verdict" in namespace and namespace["verdict"] not in verdicts:
            verdicts.append(namespace["verdict"])
    assert verdicts == ["request failed", "bad argument"]
