"""Additive 2026-10 response and request fields.

Each field is optional with a ``None`` default, so a 2026-07-shaped payload
still decodes. The conformance suite proves the 2026-10 fixtures round-trip;
these tests cover what it does not: absence, the deprecated ``modality`` view,
usage totals, and the request side of ``modality=`` and ``deployment=``.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import httpx
import pytest
import respx

from pinecone._client import Pinecone
from pinecone._internal.adapters.admin_adapter import AdminAdapter
from pinecone._internal.adapters.documents_adapter import DocumentsAdapter
from pinecone._internal.adapters.imports_adapter import ImportsAdapter
from pinecone._internal.adapters.inference_adapter import InferenceAdapter
from pinecone._internal.adapters.vectors_adapter import VectorsAdapter
from pinecone._internal.config import PineconeConfig
from pinecone.async_client.inference import AsyncInference
from pinecone.async_client.pinecone import AsyncPinecone
from pinecone.client.inference import Inference
from pinecone.models.documents.responses import (
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)
from pinecone.models.inference.models import ModelInfo
from pinecone.models.vectors.query_aggregator import QueryResultsAggregator
from pinecone.models.vectors.responses import QueryResponse
from pinecone.models.vectors.usage import Usage
from tests.factories import make_model_info
from tests.unit.json_reference import reference_dumps

CONTROL_URL = "https://api.pinecone.io"
INFERENCE_URL = "https://api.test.pinecone.io"

_ABSENT: Any = object()


def _json(payload: dict[str, Any]) -> bytes:
    return reference_dumps(payload)


def _response(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=payload)


def test_search_records_usage_decodes_egress_bytes() -> None:
    result = VectorsAdapter.to_search_response(
        _json({"result": {"hits": []}, "usage": {"read_units": 3, "egress_bytes": 1024}})
    )
    assert result.usage.egress_bytes == 1024


def test_search_records_usage_without_egress_bytes_reads_none() -> None:
    result = VectorsAdapter.to_search_response(
        _json({"result": {"hits": []}, "usage": {"read_units": 3}})
    )
    assert result.usage.egress_bytes is None


@pytest.mark.parametrize(
    ("convert", "body"),
    [
        (
            DocumentsAdapter.to_search_response,
            {"matches": [], "namespace": "ns", "usage": {"read_units": 5, "egress_bytes": 1024}},
        ),
        (
            DocumentsAdapter.to_fetch_response,
            {"documents": {}, "namespace": "ns", "usage": {"read_units": 5, "egress_bytes": 1024}},
        ),
        (
            DocumentsAdapter.to_list_response,
            {"documents": [], "namespace": "ns", "usage": {"read_units": 1, "egress_bytes": 1024}},
        ),
    ],
    ids=["search", "fetch", "list"],
)
def test_document_usage_decodes_egress_bytes(convert: Any, body: dict[str, Any]) -> None:
    assert convert(_response(body)).usage.egress_bytes == 1024
    del body["usage"]["egress_bytes"]
    assert convert(_response(body)).usage.egress_bytes is None


@pytest.mark.parametrize(
    ("cls", "body"),
    [
        (
            SearchDocumentsResponse,
            {
                "matches": [],
                "namespace": "ns",
                "usage": {"read_units": 5, "embed_total_tokens": 7, "egress_bytes": 1024},
            },
        ),
        (
            FetchDocumentsResponse,
            {"documents": {}, "namespace": "ns", "usage": {"read_units": 5, "egress_bytes": 1024}},
        ),
    ],
    ids=["search", "fetch"],
)
def test_document_response_dict_round_trip_keeps_egress_bytes(
    cls: Any, body: dict[str, Any]
) -> None:
    response = cls.from_dict(body)
    assert response.usage.egress_bytes == 1024
    assert response.to_dict() == body


def test_document_response_to_dict_omits_unreported_egress_bytes() -> None:
    response = FetchDocumentsResponse.from_dict(
        {"documents": {}, "namespace": "ns", "usage": {"read_units": 5}}
    )
    assert response.to_dict()["usage"] == {"read_units": 5}


def _query_response(usage: Usage | None) -> QueryResponse:
    return QueryResponse(matches=[], namespace="", usage=usage)


def test_query_namespaces_totals_egress_bytes() -> None:
    aggregator = QueryResultsAggregator(metric="cosine", top_k=3)
    aggregator.add_results("a", _query_response(Usage(read_units=2, egress_bytes=100)))
    aggregator.add_results("b", _query_response(Usage(read_units=3, egress_bytes=50)))
    results = aggregator.get_results()
    assert results.usage == Usage(read_units=5, egress_bytes=150)
    assert results.ns_usage["b"].egress_bytes == 50


def test_query_namespaces_egress_total_counts_only_reporting_namespaces() -> None:
    aggregator = QueryResultsAggregator(metric="cosine", top_k=3)
    aggregator.add_results("a", _query_response(Usage(read_units=2, egress_bytes=100)))
    aggregator.add_results("b", _query_response(Usage(read_units=3)))
    assert aggregator.get_results().usage.egress_bytes == 100


def test_query_namespaces_egress_total_is_none_when_nothing_reported() -> None:
    aggregator = QueryResultsAggregator(metric="cosine", top_k=3)
    aggregator.add_results("a", _query_response(Usage(read_units=2)))
    aggregator.add_results("b", _query_response(None))
    assert aggregator.get_results().usage == Usage(read_units=2)


IMPORT: dict[str, Any] = {
    "id": "101",
    "uri": "s3://bucket/prefix",
    "status": "Completed",
    "createdAt": "2026-07-01T12:00:00Z",
    "percentComplete": 100.0,
    "recordsImported": 999990,
}


def test_import_decodes_validation_result() -> None:
    model = ImportsAdapter.to_import_model(
        _json({**IMPORT, "validationResult": {"importSuccesses": 999990, "importErrors": 10}})
    )
    assert model.validation_result is not None
    assert model.validation_result.import_successes == 999990
    assert model.validation_result.import_errors == 10
    assert model.to_dict()["validation_result"] == {
        "import_successes": 999990,
        "import_errors": 10,
    }


def test_import_without_validation_result_reads_none() -> None:
    assert ImportsAdapter.to_import_model(_json(IMPORT)).validation_result is None


def test_import_list_decodes_validation_result() -> None:
    listing = ImportsAdapter.to_import_list(
        _json({"data": [{**IMPORT, "validationResult": {"importErrors": 3}}]})
    )
    result = listing[0].validation_result
    assert result is not None
    assert result.import_errors == 3
    assert result.import_successes is None


MANAGED = {"deployment_type": "managed", "cloud": "aws", "region": "us-west-2"}
BYOC = {"deployment_type": "byoc", "environment": "aws-us-east-1-b921"}


@pytest.mark.parametrize("deployment", [MANAGED, BYOC], ids=["managed", "byoc"])
@respx.mock
def test_restore_sends_deployment(deployment: dict[str, Any]) -> None:
    route = respx.post(f"{CONTROL_URL}/backups/bk-1/create-index").mock(
        return_value=httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "idx-1"})
    )
    caller_copy = copy.deepcopy(deployment)

    Pinecone(api_key="test-key").create_index_from_backup(
        name="restored", backup_id="bk-1", deployment=deployment, timeout=-1
    )

    assert json.loads(route.calls.last.request.content) == {
        "name": "restored",
        "deployment": caller_copy,
    }
    assert deployment == caller_copy


@pytest.mark.parametrize("deployment", [MANAGED, BYOC], ids=["managed", "byoc"])
@respx.mock
@pytest.mark.asyncio
async def test_async_restore_sends_the_same_body(deployment: dict[str, Any]) -> None:
    route = respx.post(f"{CONTROL_URL}/backups/bk-1/create-index").mock(
        return_value=httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "idx-1"})
    )

    async with AsyncPinecone(api_key="test-key") as pc:
        await pc.create_index_from_backup(
            name="restored", backup_id="bk-1", deployment=deployment, timeout=-1
        )

    assert json.loads(route.calls.last.request.content) == {
        "name": "restored",
        "deployment": deployment,
    }


@respx.mock
def test_restore_sends_deployment_alongside_the_other_optionals() -> None:
    route = respx.post(f"{CONTROL_URL}/backups/bk-1/create-index").mock(
        return_value=httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "idx-1"})
    )

    Pinecone(api_key="test-key").create_index_from_backup(
        name="restored",
        backup_id="bk-1",
        deletion_protection="enabled",
        tags={"env": "prod"},
        read_capacity={"mode": "OnDemand"},
        deployment=MANAGED,
        timeout=-1,
    )

    assert json.loads(route.calls.last.request.content) == {
        "name": "restored",
        "tags": {"env": "prod"},
        "deletion_protection": "enabled",
        "read_capacity": {"mode": "OnDemand"},
        "deployment": MANAGED,
    }


@respx.mock
def test_restore_without_deployment_leaves_it_off_the_wire() -> None:
    route = respx.post(f"{CONTROL_URL}/backups/bk-1/create-index").mock(
        return_value=httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "idx-1"})
    )

    Pinecone(api_key="test-key").create_index_from_backup(
        name="restored", backup_id="bk-1", timeout=-1
    )

    assert "deployment" not in json.loads(route.calls.last.request.content)


def test_search_records_decodes_namespace() -> None:
    result = VectorsAdapter.to_search_response(
        _json({"result": {"hits": []}, "usage": {"read_units": 1}, "namespace": "movies"})
    )
    assert result.namespace == "movies"
    assert result["namespace"] == "movies"


def test_search_records_without_namespace_reads_none() -> None:
    result = VectorsAdapter.to_search_response(
        _json({"result": {"hits": []}, "usage": {"read_units": 1}})
    )
    assert result.namespace is None


def _model_info(**overrides: Any) -> ModelInfo:
    payload = make_model_info(**overrides)
    for key in [k for k, v in overrides.items() if v is _ABSENT]:
        del payload[key]
    return InferenceAdapter.to_model_info(_json(payload))


def test_model_info_decodes_supported_on() -> None:
    info = _model_info(supported_on=["standalone_inference", "document_index"])
    assert info.supported_on == ["standalone_inference", "document_index"]


def test_model_info_without_supported_on_reads_none() -> None:
    assert _model_info().supported_on is None


def test_model_info_decodes_modalities() -> None:
    info = _model_info(modalities=["image", "text"])
    assert info.modalities == ["image", "text"]
    assert info["modalities"] == ["image", "text"]


@pytest.mark.parametrize("modalities", [["image", "text"], ["text", "image"]])
def test_modality_reads_text_for_a_multimodal_model_in_either_order(
    modalities: list[str],
) -> None:
    assert _model_info(modalities=modalities).modality == "text"


@pytest.mark.parametrize("modalities", [["image", "pdf"], ["pdf", "image"]])
def test_modality_is_none_for_a_multimodal_model_without_text(modalities: list[str]) -> None:
    assert _model_info(modalities=modalities).modality is None


def test_modality_reads_the_only_modality() -> None:
    assert _model_info(modalities=["image"]).modality == "image"


def test_modality_is_none_when_modalities_is_empty() -> None:
    assert _model_info(modalities=[]).modality is None


def test_a_2026_07_payload_still_decodes_and_fills_modalities() -> None:
    info = _model_info(modalities=_ABSENT, modality="text")
    assert info.modality == "text"
    assert info.modalities == ["text"]


def test_model_info_with_neither_modality_field_reads_none_for_both() -> None:
    info = _model_info(modalities=_ABSENT)
    assert info.modality is None
    assert info.modalities is None


def test_model_info_values_the_server_may_add_pass_through() -> None:
    info = _model_info(modalities=["video"], supported_on=["future_surface"])
    assert info.modalities == ["video"]
    assert info.modality == "video"
    assert info.supported_on == ["future_surface"]


@pytest.fixture
def config() -> PineconeConfig:
    return PineconeConfig(api_key="test-key", host=INFERENCE_URL)


def _models_route() -> respx.Route:
    return respx.get(f"{INFERENCE_URL}/models").mock(
        return_value=httpx.Response(200, json={"models": [make_model_info()]})
    )


@respx.mock
def test_list_models_sends_modality(config: PineconeConfig) -> None:
    route = _models_route()
    Inference(config=config).list_models(type="embed", modality="image")
    assert dict(route.calls.last.request.url.params) == {"type": "embed", "modality": "image"}


@respx.mock
def test_list_models_sends_an_unlisted_modality_as_given(config: PineconeConfig) -> None:
    route = _models_route()
    Inference(config=config).list_models(modality="video")
    assert route.calls.last.request.url.params["modality"] == "video"


@respx.mock
def test_list_models_omits_modality_by_default(config: PineconeConfig) -> None:
    route = _models_route()
    Inference(config=config).list_models()
    assert "modality" not in route.calls.last.request.url.params


@respx.mock
def test_model_list_delegate_forwards_modality(config: PineconeConfig) -> None:
    route = _models_route()
    Inference(config=config).model.list(modality="pdf")
    assert route.calls.last.request.url.params["modality"] == "pdf"


@respx.mock
@pytest.mark.asyncio
async def test_async_list_models_sends_modality(config: PineconeConfig) -> None:
    route = _models_route()
    await AsyncInference(config=config).list_models(type="embed", modality="image")
    assert dict(route.calls.last.request.url.params) == {"type": "embed", "modality": "image"}


@respx.mock
@pytest.mark.asyncio
async def test_async_model_list_delegate_forwards_modality(config: PineconeConfig) -> None:
    route = _models_route()
    await AsyncInference(config=config).model.list(modality="pdf")
    assert route.calls.last.request.url.params["modality"] == "pdf"


API_KEY: dict[str, Any] = {
    "id": "7a2c1d3e-8f4b-4a5c-9d6e-0f1a2b3c4d5e",
    "name": "devkey",
    "project_id": "5c8b1a1e-4e6b-4c1a-9a1e-9c8b1a1e4e6b",
    "roles": ["ProjectEditor"],
}


@pytest.mark.parametrize(
    ("created_at", "expected"),
    [("2026-04-10T15:23:00Z", "2026-04-10T15:23:00Z"), (None, None), (_ABSENT, None)],
    ids=["set", "null", "absent"],
)
def test_api_key_created_at(created_at: Any, expected: str | None) -> None:
    payload = dict(API_KEY) if created_at is _ABSENT else {**API_KEY, "created_at": created_at}
    assert AdminAdapter.to_api_key(_json(payload)).created_at == expected


def test_api_key_list_decodes_created_at() -> None:
    listing = AdminAdapter.to_api_key_list(
        _json({"data": [{**API_KEY, "created_at": "2026-04-10T15:23:00Z"}]})
    )
    assert listing[0].created_at == "2026-04-10T15:23:00Z"


USER: dict[str, Any] = {
    "id": "e2e92523-85dc-4142-b8c2-e681be8b78df",
    "email": "alice@example.com",
}


def test_user_decodes_accounts() -> None:
    user = AdminAdapter.to_user(
        _json(
            {
                **USER,
                "accounts": [{"type": "sso", "name_id": "alice@example.com"}, {"type": "personal"}],
            }
        )
    )
    assert user.accounts is not None
    assert [(a.type, a.name_id) for a in user.accounts] == [
        ("sso", "alice@example.com"),
        ("personal", None),
    ]
    assert user.to_dict()["accounts"] == [
        {"type": "sso", "name_id": "alice@example.com"},
        {"type": "personal", "name_id": None},
    ]


def test_user_without_accounts_reads_none() -> None:
    assert AdminAdapter.to_user(_json(USER)).accounts is None


def test_user_account_type_the_server_may_add_passes_through() -> None:
    user = AdminAdapter.to_user(_json({**USER, "accounts": [{"type": "scim"}]}))
    assert user.accounts is not None
    assert user.accounts[0].type == "scim"


def test_user_list_decodes_accounts() -> None:
    listing = AdminAdapter.to_user_list(
        _json({"data": [{**USER, "accounts": [{"type": "personal"}]}]})
    )
    assert listing[0].accounts is not None
    assert listing[0].accounts[0].type == "personal"
