"""An index made by create_for_model reports its semantic_text field's dimension."""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import msgspec
import pytest
import respx

from pinecone import AsyncPinecone, IndexModel, Pinecone
from pinecone._internal.constants import DEFAULT_BASE_URL
from pinecone.models.indexes.schema import SemanticTextField

BASE = DEFAULT_BASE_URL

CAPTURED: dict[str, Any] = {
    "deletion_protection": "disabled",
    "deployment": {
        "cloud": "aws",
        "deployment_type": "managed",
        "environment": "local",
        "region": "us-east-1",
    },
    "host": "semantic-text-index-abc123.svc.example.invalid",
    "name": "semantic-text-index",
    "read_capacity": {
        "mode": "OnDemand",
        "status": {"current_replicas": None, "current_shards": None, "state": "Ready"},
    },
    "schema": {
        "fields": {
            "chunk": {
                "description": None,
                "dimension": 1024,
                "metric": "cosine",
                "model": "llama-text-embed-v2",
                "read_parameters": {"dimension": 1024, "input_type": "query", "truncate": "END"},
                "type": "semantic_text",
                "write_parameters": {
                    "dimension": 1024,
                    "input_type": "passage",
                    "truncate": "END",
                },
            }
        }
    },
    "status": {"ready": True, "state": "Ready"},
    "tags": {"from": "cfm"},
}


def _with_dimension(value: Any) -> dict[str, Any]:
    body = copy.deepcopy(CAPTURED)
    field = body["schema"]["fields"]["chunk"]
    if value == "absent":
        del field["dimension"]
    else:
        field["dimension"] = value
    return body


@pytest.fixture
def pc() -> Iterator[Pinecone]:
    client = Pinecone(api_key="test-key")
    yield client
    client.close()


@pytest.fixture
async def apc() -> AsyncIterator[AsyncPinecone]:
    client = AsyncPinecone(api_key="test-key")
    yield client
    await client.close()


def _stub(body: dict[str, Any]) -> None:
    respx.get(f"{BASE}/indexes/{body['name']}").mock(return_value=httpx.Response(200, json=body))
    respx.get(f"{BASE}/indexes").mock(return_value=httpx.Response(200, json={"indexes": [body]}))


def _assert_reports_1024(index: IndexModel) -> None:
    field = index.schema.fields["chunk"]
    assert isinstance(field, SemanticTextField)
    assert field.dimension == 1024
    assert index.embed is not None
    assert index.embed.dimension == 1024
    assert index.embed.vector_type == "dense"
    assert index.embed.metric == "cosine"
    assert index.dimension == 1024
    assert index.metric == "cosine"
    assert index.vector_type == "dense"
    assert index["dimension"] == 1024
    assert "dimension" in index
    assert index.to_dict()["dimension"] == 1024
    assert index.schema.to_dict()["fields"]["chunk"]["dimension"] == 1024


@respx.mock
def test_describe_and_list_report_the_captured_dimension(pc: Pinecone) -> None:
    _stub(CAPTURED)

    _assert_reports_1024(pc.indexes.describe("semantic-text-index"))
    (listed,) = list(pc.indexes.list())
    _assert_reports_1024(listed)
    (legacy,) = pc.list_indexes()
    _assert_reports_1024(legacy)


@respx.mock
async def test_async_describe_and_list_report_the_captured_dimension(
    apc: AsyncPinecone,
) -> None:
    _stub(CAPTURED)

    _assert_reports_1024(await apc.indexes.describe("semantic-text-index"))
    listed = [index async for index in apc.indexes.list()]
    assert len(listed) == 1
    _assert_reports_1024(listed[0])


@pytest.mark.parametrize("wire", [0, None, "absent"], ids=["zero", "null", "absent"])
def test_zero_null_or_absent_reads_as_no_dimension(wire: Any) -> None:
    index = msgspec.convert(_with_dimension(wire), IndexModel)

    field = index.schema.fields["chunk"]
    assert isinstance(field, SemanticTextField)
    assert field.dimension is None
    assert index.embed is not None
    assert index.embed.dimension is None
    assert index.embed.vector_type is None
    assert index.metric == "cosine"
    for name in ("dimension", "vector_type"):
        with pytest.raises(AttributeError):
            getattr(index, name)
        assert name not in index


@respx.mock
async def test_async_describe_reads_a_sparse_model_zero_as_none(apc: AsyncPinecone) -> None:
    _stub(_with_dimension(0))

    index = await apc.indexes.describe("semantic-text-index")

    assert index.embed is not None and index.embed.dimension is None


def test_a_field_built_in_code_maps_zero_to_none_too() -> None:
    assert SemanticTextField(model="m", dimension=0).dimension is None
    assert SemanticTextField(model="m", dimension=768).dimension == 768


def test_two_semantic_fields_stay_ambiguous() -> None:
    body = copy.deepcopy(CAPTURED)
    body["schema"]["fields"]["other"] = dict(body["schema"]["fields"]["chunk"], dimension=512)

    index = msgspec.convert(body, IndexModel)

    for name in ("dimension", "metric", "vector_type", "embed"):
        with pytest.raises(AttributeError):
            getattr(index, name)


def test_a_dense_field_still_wins_over_a_semantic_field() -> None:
    body = copy.deepcopy(CAPTURED)
    body["schema"]["fields"]["embedding"] = {
        "type": "dense_vector",
        "dimension": 8,
        "metric": "euclidean",
    }

    index = msgspec.convert(body, IndexModel)

    assert index.dimension == 8
    assert index.metric == "euclidean"
    assert index.embed is not None and index.embed.dimension == 1024
