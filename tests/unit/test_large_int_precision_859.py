"""Integers above 2**53 in a document write warn but are still sent (issue #859).

Pinecone stores every number as a 64-bit float, which holds integers exactly
only up to 2**53 in magnitude. A snowflake ID or nanosecond timestamp stored as
an int came back as a different number with no warning. Upsert and update now
emit a ``UserWarning`` naming the first offending path, and send the request
unchanged.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone.async_client.async_index import AsyncIndex
from pinecone.index import Index

INDEX_HOST = "large-int-index-abc123.svc.us-east-1-aws.pinecone.io"
NS = "ns"
SNOWFLAKE = 1789012345678901234


@pytest.fixture
def index() -> Iterator[Index]:
    client = Index(host=INDEX_HOST, api_key="test-key")
    yield client
    client.close()


@pytest.fixture
async def async_index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=INDEX_HOST, api_key="test-key")
    yield client
    await client.close()


def _mock_all() -> respx.Route:
    return respx.route(host=INDEX_HOST).mock(
        return_value=httpx.Response(202, json={"upserted_count": 2})
    )


def _docs(value: int) -> list[dict[str, Any]]:
    return [
        {"_id": "i0", "v": [0.1, 0.2], "small": 42},
        {"_id": "i1", "v": [0.1, 0.2], "snowflake": value},
    ]


def _sent_body(route: respx.Route) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls.last.request.content)
    return body


@pytest.mark.parametrize("value", [2**53 + 1, SNOWFLAKE, 2**63 - 1, -(2**53) - 3])
@respx.mock
def test_documents_upsert_warns_and_still_sends(index: Index, value: int) -> None:
    route = _mock_all()
    with pytest.warns(
        UserWarning,
        match=r"documents\[1\]\.snowflake .*round to the same float\. To keep it exact, store it as a string\.$",
    ):
        index.documents.upsert(namespace=NS, documents=_docs(value))
    assert route.called
    assert _sent_body(route)["documents"][1]["snowflake"] == value


@pytest.mark.parametrize("value", [2**53 + 1, SNOWFLAKE, 2**63 - 1, -(2**53) - 3])
@respx.mock
async def test_async_documents_upsert_warns_and_still_sends(
    async_index: AsyncIndex, value: int
) -> None:
    route = _mock_all()
    with pytest.warns(
        UserWarning,
        match=r"documents\[1\]\.snowflake .*round to the same float\. To keep it exact, store it as a string\.$",
    ):
        await async_index.documents.upsert(namespace=NS, documents=_docs(value))
    assert route.called
    assert _sent_body(route)["documents"][1]["snowflake"] == value


@pytest.mark.parametrize("value", [42, 2**53, -(2**53), True, 1.8e18])
@respx.mock
def test_documents_upsert_exact_values_do_not_warn(index: Index, value: Any) -> None:
    _mock_all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        index.documents.upsert(namespace=NS, documents=_docs(value))


@respx.mock
def test_warning_points_at_caller_line(index: Index) -> None:
    _mock_all()
    with pytest.warns(UserWarning, match=r"2\*\*53") as record:
        index.documents.upsert(namespace=NS, documents=_docs(SNOWFLAKE))
    assert record[0].filename == __file__


@respx.mock
async def test_async_warning_points_at_caller_line(async_index: AsyncIndex) -> None:
    _mock_all()
    with pytest.warns(UserWarning, match=r"2\*\*53") as record:
        await async_index.documents.update(
            namespace=NS, documents=[{"_id": "i1", "snowflake": SNOWFLAKE}]
        )
    assert record[0].filename == __file__


@respx.mock
def test_nested_and_list_values_are_named(index: Index) -> None:
    _mock_all()
    docs = [{"_id": "i0", "v": [0.1, 0.2], "meta": {"ids": [1, 2, SNOWFLAKE]}, "ts": SNOWFLAKE}]
    with pytest.warns(UserWarning, match=r"2\*\*53") as record:
        index.documents.upsert(namespace=NS, documents=docs)
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith("documents[0].meta.ids[2] holds an integer")
    assert "as does 1 other value" in message


@respx.mock
def test_documents_batch_upsert_warns(index: Index) -> None:
    route = _mock_all()
    with pytest.warns(UserWarning, match=r"documents\[1\]\.snowflake"):
        index.documents.batch_upsert(namespace=NS, documents=_docs(SNOWFLAKE), show_progress=False)
    assert route.called


@respx.mock
async def test_async_documents_batch_upsert_warns(async_index: AsyncIndex) -> None:
    route = _mock_all()
    with pytest.warns(UserWarning, match=r"documents\[1\]\.snowflake"):
        await async_index.documents.batch_upsert(
            namespace=NS, documents=_docs(SNOWFLAKE), show_progress=False
        )
    assert route.called


@respx.mock
def test_documents_update_by_id_warns_and_still_sends(index: Index) -> None:
    route = _mock_all()
    with pytest.warns(UserWarning, match=r"documents\[0\]\.snowflake"):
        index.documents.update(namespace=NS, documents=[{"_id": "i1", "snowflake": SNOWFLAKE}])
    assert _sent_body(route)["documents"][0]["snowflake"] == SNOWFLAKE


@respx.mock
def test_documents_update_by_filter_warns_and_still_sends(index: Index) -> None:
    route = _mock_all()
    with pytest.warns(UserWarning, match=r"set_fields\.snowflake"):
        index.documents.update(
            namespace=NS, filter={"small": {"$eq": 42}}, set_fields={"snowflake": SNOWFLAKE}
        )
    assert _sent_body(route)["set_fields"]["snowflake"] == SNOWFLAKE


@respx.mock
async def test_async_documents_update_by_filter_warns_and_still_sends(
    async_index: AsyncIndex,
) -> None:
    route = _mock_all()
    with pytest.warns(UserWarning, match=r"set_fields\.snowflake"):
        await async_index.documents.update(
            namespace=NS, filter={"small": {"$eq": 42}}, set_fields={"snowflake": SNOWFLAKE}
        )
    assert _sent_body(route)["set_fields"]["snowflake"] == SNOWFLAKE
