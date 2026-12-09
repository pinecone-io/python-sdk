"""A skipped schema field that may be a dense vector leaves the legacy vector accessors unresolved."""

from __future__ import annotations

import copy
import pickle
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone._internal.constants import DEFAULT_BASE_URL
from pinecone.models.indexes.index import IndexModel

BASE = DEFAULT_BASE_URL
LEGACY = ("dimension", "metric", "vector_type")


def _index(fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "movies",
        "host": "movies-abc.svc.pinecone.io",
        "status": {"ready": True, "state": "Ready"},
        "deletion_protection": "disabled",
        "schema": {"fields": fields},
        "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
    }


DENSE = {"type": "dense_vector", "dimension": 4, "metric": "cosine"}
SPARSE = {"type": "sparse_vector"}

UNKNOWN_DENSE_SLOT = _index(
    {"_values": {"type": "geo_point", "dimension": 4, "metric": "cosine"}, "_sparse_values": SPARSE}
)
UNKNOWN_NAMED_DENSE = _index({"emb": {"type": "multivector", "dimension": 4}, "kw": SPARSE})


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


def _assert_unresolved(model: IndexModel) -> None:
    for name in LEGACY:
        with pytest.raises(AttributeError, match="does not know"):
            getattr(model, name)
        with pytest.raises(KeyError):
            model[name]
        assert name not in model
        assert name not in model.to_dict()


def _mock(body: dict[str, Any]) -> None:
    respx.get(f"{BASE}/indexes/movies").mock(return_value=httpx.Response(200, json=body))
    respx.get(f"{BASE}/indexes").mock(return_value=httpx.Response(200, json={"indexes": [body]}))


@pytest.mark.parametrize("body", [UNKNOWN_DENSE_SLOT, UNKNOWN_NAMED_DENSE], ids=["_values", "emb"])
@respx.mock
def test_describe_and_list_do_not_resolve_from_the_remaining_sparse_field(
    pc: Pinecone, body: dict[str, Any]
) -> None:
    _mock(body)

    _assert_unresolved(pc.indexes.describe("movies"))
    _assert_unresolved(pc.indexes.list().to_list()[0])


@pytest.mark.parametrize("body", [UNKNOWN_DENSE_SLOT, UNKNOWN_NAMED_DENSE], ids=["_values", "emb"])
@respx.mock
async def test_async_describe_and_list_do_not_resolve_from_the_remaining_sparse_field(
    apc: AsyncPinecone, body: dict[str, Any]
) -> None:
    _mock(body)

    _assert_unresolved(await apc.indexes.describe("movies"))
    _assert_unresolved((await apc.indexes.list().to_list())[0])


@pytest.mark.parametrize(
    "fields",
    [
        {"_values": DENSE, "_sparse_values": SPARSE, "title": {"type": "geo_point"}},
        {"_values": DENSE, "_sparse_values": {"type": "sparse_matrix"}},
    ],
    ids=["unknown-non-vector-field", "unknown-sparse-slot"],
)
@respx.mock
def test_a_skipped_field_that_cannot_be_dense_keeps_the_accessors(
    pc: Pinecone, fields: dict[str, Any]
) -> None:
    _mock(_index(fields))

    for model in (pc.indexes.describe("movies"), pc.indexes.list().to_list()[0]):
        assert (model.vector_type, model.metric, model.dimension) == ("dense", "cosine", 4)


@respx.mock
def test_copies_and_pickles_keep_the_accessors_unresolved(pc: Pinecone) -> None:
    _mock(UNKNOWN_DENSE_SLOT)
    model = pc.indexes.describe("movies")

    pickled = pickle.loads(pickle.dumps(model))  # noqa: S301
    for clone in (copy.copy(model), copy.deepcopy(model), pickled):
        _assert_unresolved(clone)
