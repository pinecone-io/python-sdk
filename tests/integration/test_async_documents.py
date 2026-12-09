"""Integration tests for the document operations on AsyncIndex (#134).

The async mirror of ``tests/integration/test_documents.py``, using the same
``documents_index_host`` fixture: a throwaway index with a ``dense_vector``
field named ``embedding`` (dimension 4) and a full-text-searchable string field
named ``content``, or the index at ``PINECONE_DOCUMENTS_INDEX_HOST`` when that
is set. Setup instructions, including the minicone recipe, are in that
module's docstring::

    PINECONE_DOCUMENTS_INDEX_HOST=http://127.0.0.1:5081 PINECONE_API_KEY=mockkey \\
      uv run pytest tests/integration/test_async_documents.py -v

Known simulator gaps (tests fail against minicone, pass against production):
text scoring with ``fields:[...]`` (pinecone-io/minicone#47 — production
accepts ``fields``, tracked upstream as #147), ``query_string`` scoring
(explicitly unimplemented in the simulator), and the ``include_fields``
semantics pinned by
``test_include_fields_semantics_differ_between_search_and_fetch``
(pinecone-io/minicone#325 and #327 — the simulator returns every field when
search omits ``include_fields``, and treats ``["*"]`` as a literal field name).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest

from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors import NotFoundError
from pinecone.models.documents.responses import (
    DeleteDocumentsResponse,
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)
from pinecone.models.documents.score_by import DenseVectorQuery, TextQuery
from tests.integration.conftest import async_poll_until

pytestmark = [pytest.mark.integration]

DOCS = [
    {
        "_id": "doc-1",
        "content": "Machine learning is a subset of artificial intelligence.",
        "embedding": [1.0, 0.0, 0.0, 0.0],
        "category": "tech",
    },
    {
        "_id": "doc-2",
        "content": "Deep learning uses neural networks with many layers.",
        "embedding": [0.0, 1.0, 0.0, 0.0],
        "category": "research",
    },
    {
        "_id": "doc-3",
        "content": "Rome was not built in a day.",
        "embedding": [0.0, 0.0, 1.0, 0.0],
        "category": "history",
    },
]


@pytest.fixture
async def index(documents_index_host: str) -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=documents_index_host)
    yield client
    await client.close()


@pytest.fixture
async def namespace(index: AsyncIndex) -> AsyncIterator[str]:
    name = f"it async docs/{uuid.uuid4().hex[:8]}"
    yield name
    with contextlib.suppress(NotFoundError):
        await index.documents.delete(namespace=name, delete_all=True)


async def _wait_for_ids(
    index: AsyncIndex, namespace: str, expected: set[str], timeout: float = 60.0
) -> FetchDocumentsResponse:
    deadline = time.time() + timeout
    while True:
        response = await index.documents.fetch(namespace=namespace, ids=sorted(expected))
        if set(response.documents) == expected:
            return response
        if time.time() > deadline:
            raise TimeoutError(f"documents {expected} not fetchable in {namespace!r}")
        await asyncio.sleep(1)


async def _wait_until_searchable(
    index: AsyncIndex, namespace: str, expected: set[str], timeout: float = 120.0
) -> None:
    """Wait for search to see ``expected``, the namespace's full contents.

    Fetch by id and search see a write within about a second, but the first
    few searches to see the documents can alternate with ones that miss them.
    Wait for three consecutive complete results. A filtered fetch lags further;
    see ``_fetch_by_filter_until``.
    """
    deadline = time.time() + timeout
    streak = 0
    while True:
        response = await index.documents.search(
            namespace=namespace,
            top_k=len(expected),
            score_by=[DenseVectorQuery(field="embedding", values=[1.0, 0.0, 0.0, 0.0])],
        )
        streak = streak + 1 if {match._id for match in response.matches} == expected else 0
        if streak == 3:
            return
        if time.time() > deadline:
            raise TimeoutError(f"documents {expected} not searchable in {namespace!r}")
        await asyncio.sleep(1)


async def _search_until(
    index: AsyncIndex, namespace: str, expected: set[str], timeout: float = 120.0, **search: Any
) -> SearchDocumentsResponse:
    """Run a search until it returns exactly the ``expected`` ids, and return that response.

    For a few seconds after documents become searchable, any single search,
    filtered or not, can still come back empty, even after
    ``_wait_until_searchable`` has seen three complete results. A test that
    asserts on a search result polls that same search instead.
    """
    deadline = time.time() + timeout
    while True:
        response = await index.documents.search(namespace=namespace, **search)
        if {match._id for match in response.matches} == expected:
            return response
        if time.time() > deadline:
            raise TimeoutError(f"search {search} never returned {expected} in {namespace!r}")
        await asyncio.sleep(1)


async def _fetch_by_filter_until(
    index: AsyncIndex, namespace: str, filter: dict[str, Any], expected: set[str]
) -> FetchDocumentsResponse:
    """Run a filtered fetch until it returns exactly the ``expected`` ids, and return that response.

    Fetch by id and search see a write within about a second, but a filtered
    fetch sees it only once the backend has persisted it. In December 2026 a
    backend change stretched that lag from a few seconds to about a minute, and
    a 60 s wait began timing out, so the wait allows 180 s. A filtered delete
    or update sent before then still applies but reports ``matched_records=0``,
    so tests gate filter writes on this wait too.
    """
    return cast(
        FetchDocumentsResponse,
        await async_poll_until(
            query_fn=lambda: index.documents.fetch(
                namespace=namespace, filter=filter, include_fields=["category"]
            ),
            check_fn=lambda r: set(r.documents) == expected,
            timeout=180,
            interval=1,
            description=f"fetch by filter {filter} returns {expected} in {namespace!r}",
        ),
    )


async def test_upsert_fetch_by_ids_and_filter(index: AsyncIndex, namespace: str) -> None:
    result = await index.documents.upsert(namespace=namespace, documents=DOCS)
    assert result.upserted_count == 3

    fetched = await _wait_for_ids(index, namespace, {"doc-1", "doc-2", "doc-3"})
    await _wait_until_searchable(index, namespace, {"doc-1", "doc-2", "doc-3"})
    assert fetched.documents["doc-1"].category == "tech"
    assert fetched.usage is not None

    missing_tolerated = await index.documents.fetch(
        namespace=namespace, ids=["doc-1", "definitely-missing"]
    )
    assert set(missing_tolerated.documents) == {"doc-1"}

    filtered = await _fetch_by_filter_until(
        index, namespace, {"category": {"$eq": "tech"}}, {"doc-1"}
    )
    assert set(filtered.documents) == {"doc-1"}


async def test_search_documents_dense(index: AsyncIndex, namespace: str) -> None:
    await index.documents.upsert(namespace=namespace, documents=DOCS)
    response = await _search_until(
        index,
        namespace,
        {"doc-2", "doc-3"},
        top_k=2,
        score_by=[DenseVectorQuery(field="embedding", values=[0.0, 1.0, 0.0, 0.0])],
        include_fields=["category"],
        filter={"category": {"$in": ["research", "history"]}},
    )
    assert response.matches
    assert response.matches[0]._id == "doc-2"
    assert response.matches[0].category == "research"
    assert response.usage is not None


async def test_include_fields_semantics_differ_between_search_and_fetch(
    index: AsyncIndex, namespace: str
) -> None:
    """Pins the search/fetch asymmetry that pinecone-io/python-sdk-internal#544 hit.

    The server resolves an empty field list per-operation rather than globally
    (``EmptySemantics`` in ``query-router``): search drops every field, fetch
    keeps every field. ``["*"]`` means all fields on both. Omitting the key and
    sending ``[]`` are indistinguishable server-side, so both are asserted.
    """
    await index.documents.upsert(namespace=namespace, documents=DOCS)
    score_by = [DenseVectorQuery(field="embedding", values=[1.0, 0.0, 0.0, 0.0])]

    omitted = await _search_until(index, namespace, {"doc-1"}, top_k=1, score_by=score_by)
    assert set(omitted.matches[0].to_dict()) == {"_id", "_score"}

    empty = await _search_until(
        index, namespace, {"doc-1"}, top_k=1, score_by=score_by, include_fields=[]
    )
    assert set(empty.matches[0].to_dict()) == {"_id", "_score"}

    wildcard = await _search_until(
        index, namespace, {"doc-1"}, top_k=1, score_by=score_by, include_fields=["*"]
    )
    assert {"content", "category"} <= set(wildcard.matches[0].to_dict())

    for include_fields in (None, [], ["*"]):
        fetched = await index.documents.fetch(
            namespace=namespace, ids=["doc-1"], include_fields=include_fields
        )
        assert {"content", "category"} <= set(fetched.documents["doc-1"].to_dict()), (
            f"fetch with include_fields={include_fields!r} should return every field"
        )


async def test_search_documents_text(index: AsyncIndex, namespace: str) -> None:
    await index.documents.upsert(namespace=namespace, documents=DOCS)
    response = await _search_until(
        index,
        namespace,
        {"doc-1", "doc-2"},
        top_k=3,
        score_by=[TextQuery(query="machine learning", fields=["content"])],
    )
    assert response.matches
    assert response.matches[0]._id == "doc-1"


async def test_delete_documents_by_ids_filter_and_all(index: AsyncIndex, namespace: str) -> None:
    await index.documents.upsert(namespace=namespace, documents=DOCS)
    await _wait_until_searchable(index, namespace, {"doc-1", "doc-2", "doc-3"})

    by_ids = await index.documents.delete(namespace=namespace, ids=["doc-3"])
    assert by_ids.matched_records is None

    await _fetch_by_filter_until(index, namespace, {"category": {"$eq": "research"}}, {"doc-2"})
    by_filter = await index.documents.delete(
        namespace=namespace, filter={"category": {"$eq": "research"}}
    )
    assert by_filter.matched_records == 1

    deadline = time.time() + 60
    while True:
        remaining = await index.documents.fetch(
            namespace=namespace, ids=["doc-1", "doc-2", "doc-3"]
        )
        if set(remaining.documents) == {"doc-1"} or time.time() > deadline:
            break
        await asyncio.sleep(1)
    assert set(remaining.documents) == {"doc-1"}

    all_docs = await index.documents.delete(namespace=namespace, delete_all=True)
    assert isinstance(all_docs, DeleteDocumentsResponse)
    assert all_docs.matched_records is None, (
        "matched_records is populated only for a filtered delete; delete_all reports no count"
    )

    deadline = time.time() + 60
    while True:
        emptied = await index.documents.fetch(namespace=namespace, ids=["doc-1", "doc-2", "doc-3"])
        if not emptied.documents or time.time() > deadline:
            break
        await asyncio.sleep(1)
    assert emptied.documents == {}, "delete_all left documents behind"


async def test_update_documents_per_id_and_by_filter(index: AsyncIndex, namespace: str) -> None:
    await index.documents.upsert(namespace=namespace, documents=DOCS)
    await _wait_until_searchable(index, namespace, {"doc-1", "doc-2", "doc-3"})

    per_id = await index.documents.update(
        namespace=namespace,
        documents=[
            {"_id": "doc-1", "category": "tech-updated"},
            {"_id": "doc-2", "_remove_fields": ["category"]},
            {"_id": "definitely-missing", "category": "no-op"},
        ],
    )
    assert per_id.matched_records is None

    deadline = time.time() + 60
    while True:
        patched = await index.documents.fetch(namespace=namespace, ids=["doc-1", "doc-2"])
        settled = patched.documents["doc-1"].get("category") == "tech-updated" and (
            patched.documents["doc-2"].get("category") is None
        )
        if settled or time.time() > deadline:
            break
        await asyncio.sleep(1)
    assert patched.documents["doc-1"].get("category") == "tech-updated"
    assert patched.documents["doc-2"].get("category") is None

    await _fetch_by_filter_until(index, namespace, {"category": {"$eq": "history"}}, {"doc-3"})
    by_filter = await index.documents.update(
        namespace=namespace,
        filter={"category": {"$eq": "history"}},
        set_fields={"category": "archive"},
    )
    assert by_filter.matched_records == 1


async def test_list_documents_pages_and_prefix(index: AsyncIndex, namespace: str) -> None:
    docs = [
        {"_id": f"list-{i:03d}", "content": f"document {i}", "embedding": [1.0, 0.0, 0.0, 0.0]}
        for i in range(25)
    ]
    await index.documents.upsert(namespace=namespace, documents=docs)
    await _wait_for_ids(index, namespace, {"list-000", "list-012", "list-024"})

    listed = await index.documents.list(namespace=namespace, prefix="list-").to_list()
    assert [record.id for record in listed] == sorted(str(doc["_id"]) for doc in docs)

    paginator = index.documents.list(namespace=namespace, prefix="list-", limit=10)
    pages = [page async for page in paginator.pages()]
    assert len(pages) >= 3
    assert len(pages[0].items) == 10
    assert paginator.pagination_token is None

    narrowed = await index.documents.list(namespace=namespace, prefix="list-01").to_list()
    assert [record.id for record in narrowed] == [f"list-01{i}" for i in range(10)]

    absent = await index.documents.list(namespace=namespace, prefix="no-such-prefix-").to_list()
    assert absent == []


async def test_batch_upsert_documents(index: AsyncIndex, namespace: str) -> None:
    docs = [
        {
            "_id": f"bulk-{i}",
            "content": f"bulk document {i}",
            "embedding": [0.1, 0.2, 0.3, (i % 7) / 7.0],
        }
        for i in range(120)
    ]
    result = await index.documents.batch_upsert(
        namespace=namespace, documents=docs, batch_size=50, show_progress=False
    )
    assert result.total_item_count == 120
    assert result.successful_item_count == 120
    assert result.failed_item_count == 0
    assert result.total_batch_count == 3

    fetched = await _wait_for_ids(index, namespace, {"bulk-0", "bulk-59", "bulk-119"})
    assert len(fetched.documents) == 3
