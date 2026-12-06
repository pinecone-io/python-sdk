"""A REST FAILED_PRECONDITION keeps the status each endpoint sends.

The documents API answers a ``FAILED_PRECONDITION`` with HTTP 412, where the
gateway in front of the other REST endpoints sends 400. Both raise
``FailedPreconditionError`` carrying the status that arrived.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone import FailedPreconditionError
from pinecone.index import Index

HOST = "movie-recommendations-abc123.svc.us-east-1-aws.pinecone.io"
BASE_URL = f"https://{HOST}"
NS = "movies-en"
RPC_STATUS: dict[str, Any] = {"code": 9, "message": "precondition failed", "details": []}


@pytest.fixture
def index() -> Iterator[Index]:
    client = Index(host=HOST, api_key="test-key")
    yield client
    client.close()


@respx.mock
def test_documents_api_412_raises_failed_precondition_with_412(index: Index) -> None:
    respx.post(f"{BASE_URL}/namespaces/{NS}/documents/delete").mock(
        return_value=httpx.Response(412, json=RPC_STATUS)
    )

    with pytest.raises(FailedPreconditionError) as exc:
        index.documents.delete(namespace=NS, ids=["movie-42"])

    assert exc.value.status_code == 412
    assert exc.value.code == "FAILED_PRECONDITION"


@respx.mock
def test_vectors_api_400_raises_failed_precondition_with_400(index: Index) -> None:
    respx.post(f"{BASE_URL}/vectors/delete").mock(return_value=httpx.Response(400, json=RPC_STATUS))

    with pytest.raises(FailedPreconditionError) as exc:
        index.delete(ids=["movie-42"], namespace=NS)

    assert exc.value.status_code == 400
    assert exc.value.code == "FAILED_PRECONDITION"
