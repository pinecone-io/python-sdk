"""Client-side validation for the 2026-07 vector operations, async lane.

The async twin of ``tests/unit/test_vector_op_validation.py`` (#122 ∥ #123). The
rules live once in ``pinecone/_internal/validation.py`` and the expected messages
live once in that file's ``VECTOR_OP_VALIDATION_CASES``, ``QUERY_TRUTH_TABLE`` and
``QUERY_TOP_K_RANGE_TABLE`` tables; here each case id is bound to an :class:`AsyncIndex` call instead of being
restated, so the two lanes cannot drift apart in wording — a message that changes
in one fails in both.

Spec, backend and simulator provenance for every rule asserted here is recorded in
the module docstring of ``tests/unit/test_vector_op_validation.py`` rather than
duplicated: this file adds no rule of its own, it only replays the REST lane's
rules against ``AsyncIndex``.

Two accepted divergences from "tighten everything" are pinned here as they are in
the REST lane, because a later reader is more likely to add them than to remove
them: ``query``'s ``filter`` is not emptiness-checked (``QueryRequest.filter``
carries no ``minProperties`` and the backend accepts an empty struct), and
``describe_index_stats`` forwards its filter rather than second-guessing whether
this index supports filtered stats.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx
import pytest
import respx
from hypothesis import given
from hypothesis import strategies as st

from pinecone import AsyncIndex
from pinecone._internal.constants import DATA_PLANE_API_VERSION
from pinecone.errors.exceptions import ApiError, ValidationError
from tests.unit.test_vector_op_validation import (
    FBM_LIMIT_MAX,
    FILTER,
    ID_MAX,
    LIST_LIMIT_MAX,
    OVERLONG,
    PREFIX_MAX,
    QUERY_TOP_K_RANGE_TABLE,
    QUERY_TRUTH_TABLE,
    SPARSE,
    TOP_K_MAX,
    VECTOR,
    VECTOR_ID,
    VECTOR_OP_VALIDATION_CASES,
    query_kwargs,
)

INDEX_HOST = "async-vec-validation-abc123.svc.pinecone.io"
BASE_URL = f"https://{INDEX_HOST}"


@pytest.fixture
async def index() -> AsyncIterator[AsyncIndex]:
    client = AsyncIndex(host=INDEX_HOST, api_key="test-key")
    yield client
    await client.close()


def _query_response() -> dict[str, Any]:
    return {"matches": [], "namespace": "", "usage": {"readUnits": 1}}


def _fetch_response() -> dict[str, Any]:
    return {"vectors": {}, "namespace": "", "usage": {"readUnits": 1}}


def _list_response() -> dict[str, Any]:
    return {"vectors": [], "namespace": "", "usage": {"readUnits": 1}}


AsyncInvoke = Callable[[AsyncIndex], Awaitable[object]]

ASYNC_INVOCATIONS: dict[str, AsyncInvoke] = {
    "query_id_and_vector": lambda idx: idx.query(top_k=1, id=VECTOR_ID, vector=VECTOR),
    "query_id_and_sparse_vector": lambda idx: idx.query(
        top_k=1, id=VECTOR_ID, sparse_vector=SPARSE
    ),
    "query_no_selector": lambda idx: idx.query(top_k=1),
    "query_top_k_zero": lambda idx: idx.query(top_k=0, vector=VECTOR),
    "query_top_k_negative": lambda idx: idx.query(top_k=-1, vector=VECTOR),
    "query_top_k_over_max": lambda idx: idx.query(top_k=TOP_K_MAX + 1, vector=VECTOR),
    "query_non_ascii_id": lambda idx: idx.query(top_k=1, id="naïve"),
    "query_overlong_id": lambda idx: idx.query(top_k=1, id=OVERLONG),
    "delete_no_selector": lambda idx: idx.delete(),
    "delete_ids_and_filter": lambda idx: idx.delete(ids=[VECTOR_ID], filter=FILTER),
    "delete_ids_and_delete_all": lambda idx: idx.delete(ids=[VECTOR_ID], delete_all=True),
    "delete_all_and_filter": lambda idx: idx.delete(delete_all=True, filter=FILTER),
    "delete_empty_filter": lambda idx: idx.delete(filter={}),
    "delete_empty_ids": lambda idx: idx.delete(ids=[]),
    "delete_nul_id": lambda idx: idx.delete(ids=["a\x00b"]),
    "update_filter_and_values": lambda idx: idx.update(filter=FILTER, values=VECTOR),
    "update_filter_and_sparse_values": lambda idx: idx.update(filter=FILTER, sparse_values=SPARSE),
    "update_empty_filter": lambda idx: idx.update(filter={}, set_metadata={"year": 2020}),
    "update_id_and_filter": lambda idx: idx.update(id=VECTOR_ID, filter=FILTER),
    "update_no_target": lambda idx: idx.update(values=VECTOR),
    "update_empty_id": lambda idx: idx.update(id="", values=VECTOR),
    "fetch_empty_ids": lambda idx: idx.fetch(ids=[]),
    "fetch_non_ascii_id": lambda idx: idx.fetch(ids=["ok", "naïve"]),
    "fetch_overlong_id": lambda idx: idx.fetch(ids=[OVERLONG]),
    "fetch_empty_id": lambda idx: idx.fetch(ids=[""]),
    "fetch_nul_id": lambda idx: idx.fetch(ids=["a\x00b"]),
    "fetch_by_metadata_empty_filter": lambda idx: idx.fetch_by_metadata(filter={}),
    "fetch_by_metadata_limit_zero": lambda idx: idx.fetch_by_metadata(filter=FILTER, limit=0),
    "fetch_by_metadata_limit_over_max": lambda idx: idx.fetch_by_metadata(
        filter=FILTER, limit=FBM_LIMIT_MAX + 1
    ),
    "list_limit_zero": lambda idx: idx.list_paginated(limit=0),
    "list_limit_over_max": lambda idx: idx.list_paginated(limit=LIST_LIMIT_MAX + 1),
    "list_prefix_non_ascii": lambda idx: idx.list_paginated(prefix="naïve"),
    "list_prefix_overlong": lambda idx: idx.list_paginated(prefix=OVERLONG),
    "list_prefix_nul": lambda idx: idx.list_paginated(prefix="a\x00b"),
    "list_generator_limit_over_max": lambda idx: anext(idx.list(limit=LIST_LIMIT_MAX + 1)),
}
"""One :class:`AsyncIndex` call per case id in the REST lane's rejection table."""

ACCEPTED_INVOCATIONS: dict[str, AsyncInvoke] = {
    "query": lambda idx: idx.query(top_k=1, vector=VECTOR),
    "fetch": lambda idx: idx.fetch(ids=["vec-1"]),
    "fetch_by_metadata": lambda idx: idx.fetch_by_metadata(filter=FILTER),
    "delete": lambda idx: idx.delete(ids=["vec-1"]),
    "update": lambda idx: idx.update(id="vec-1", values=VECTOR),
    "list_paginated": lambda idx: idx.list_paginated(limit=10),
    "describe_index_stats": lambda idx: idx.describe_index_stats(),
}
"""The minimal legal call for each operation in this ticket's op set."""


def test_every_shared_case_is_bound_to_an_async_call() -> None:
    """A rule the REST lane grows has to be exercised here too, or parity is untested."""
    shared = {case_id for case_id, _fn, _msg in VECTOR_OP_VALIDATION_CASES}
    assert set(ASYNC_INVOCATIONS) == shared, (
        f"unbound in async={sorted(shared - set(ASYNC_INVOCATIONS))}, "
        f"unknown to the shared table={sorted(set(ASYNC_INVOCATIONS) - shared)}"
    )


@pytest.mark.parametrize(
    ("case_id", "expected"),
    [pytest.param(case_id, msg, id=case_id) for case_id, _fn, msg in VECTOR_OP_VALIDATION_CASES],
)
async def test_rejected_before_any_http_call(
    index: AsyncIndex, case_id: str, expected: str, respx_mock: respx.MockRouter
) -> None:
    with pytest.raises(ValidationError) as excinfo:
        await ASYNC_INVOCATIONS[case_id](index)

    assert str(excinfo.value) == expected
    assert not respx_mock.calls, "validation must reject before the request goes out"


@pytest.mark.parametrize(
    ("has_vector", "has_id", "has_sparse", "top_k", "accepted"),
    [pytest.param(v, i, s, k, ok, id=case_id) for case_id, v, i, s, k, ok in QUERY_TRUTH_TABLE],
)
async def test_query_selector_truth_table(
    index: AsyncIndex,
    has_vector: bool,
    has_id: bool,
    has_sparse: bool,
    top_k: int,
    accepted: bool,
    respx_mock: respx.MockRouter,
) -> None:
    route = respx_mock.post(f"{BASE_URL}/query").mock(
        return_value=httpx.Response(200, json=_query_response())
    )
    kwargs = query_kwargs(has_vector, has_id, has_sparse, top_k)

    if accepted:
        await index.query(**kwargs)
        assert route.called
    else:
        with pytest.raises(ValidationError):
            await index.query(**kwargs)
        assert not respx_mock.calls, "rejection must happen before the request goes out"


@pytest.mark.parametrize(
    ("top_k", "accepted"),
    [pytest.param(k, ok, id=case_id) for case_id, k, ok in QUERY_TOP_K_RANGE_TABLE],
)
async def test_query_top_k_range_table(
    index: AsyncIndex, top_k: int, accepted: bool, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{BASE_URL}/query").mock(
        return_value=httpx.Response(200, json=_query_response())
    )

    if accepted:
        await index.query(top_k=top_k, vector=VECTOR)
        assert json.loads(route.calls.last.request.content)["topK"] == top_k
    else:
        with pytest.raises(ValidationError):
            await index.query(top_k=top_k, vector=VECTOR)
        assert not respx_mock.calls, "rejection must happen before the request goes out"


async def test_query_sends_exactly_the_selectors_it_was_given(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """A hybrid query carries both literal forms and no ``id``."""
    route = respx_mock.post(f"{BASE_URL}/query").mock(
        return_value=httpx.Response(200, json=_query_response())
    )
    await index.query(top_k=3, vector=VECTOR, sparse_vector=SPARSE)

    body = json.loads(route.calls.last.request.content)
    assert body["vector"] == VECTOR
    assert body["sparseVector"] == SPARSE
    assert "id" not in body


@pytest.mark.parametrize(
    "vector_id",
    [
        pytest.param("a", id="single_char"),
        pytest.param("a" * ID_MAX, id="at_length_limit"),
        pytest.param("doc1#chunk2", id="hash_separator"),
        pytest.param(" ", id="single_space"),
        pytest.param("\x01", id="lowest_legal_code_point"),
        pytest.param("\x7f", id="highest_legal_code_point"),
        pytest.param("id/with/slashes", id="slashes_are_legal_in_a_query_param"),
    ],
)
async def test_fetch_accepts_legal_ids(
    index: AsyncIndex, vector_id: str, respx_mock: respx.MockRouter
) -> None:
    """The rules must not over-reject: every ID the spec admits has to reach the wire."""
    route = respx_mock.get(url__startswith=f"{BASE_URL}/vectors/fetch").mock(
        return_value=httpx.Response(200, json=_fetch_response())
    )
    await index.fetch(ids=[vector_id])

    assert route.calls.last.request.url.params.get_list("ids") == [vector_id]


async def test_fetch_accepts_many_ids_and_sends_them_all(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.get(url__startswith=f"{BASE_URL}/vectors/fetch").mock(
        return_value=httpx.Response(200, json=_fetch_response())
    )
    ids = [f"vec-{n}" for n in range(50)]
    await index.fetch(ids=ids)

    assert route.calls.last.request.url.params.get_list("ids") == ids


async def test_query_accepts_legal_id(index: AsyncIndex, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(f"{BASE_URL}/query").mock(
        return_value=httpx.Response(200, json=_query_response())
    )
    await index.query(top_k=1, id="a" * ID_MAX)

    assert route.called


async def test_update_accepts_legal_id_with_values(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{BASE_URL}/vectors/update").mock(
        return_value=httpx.Response(200, json={})
    )
    await index.update(id="vec-1", values=VECTOR, sparse_values=SPARSE)

    body = json.loads(route.calls.last.request.content)
    assert body["id"] == "vec-1"
    assert body["values"] == VECTOR


async def test_update_by_filter_accepts_set_metadata_and_dry_run(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """The legal by-filter shape: metadata only."""
    route = respx_mock.post(f"{BASE_URL}/vectors/update").mock(
        return_value=httpx.Response(200, json={"matchedRecords": 42})
    )
    result = await index.update(filter=FILTER, set_metadata={"year": 2020}, dry_run=True)

    body = json.loads(route.calls.last.request.content)
    assert body["filter"] == FILTER
    assert body["setMetadata"] == {"year": 2020}
    assert body["dryRun"] is True
    assert "values" not in body and "sparseValues" not in body
    assert result.matched_records == 42


async def test_delete_accepts_each_mode_alone(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{BASE_URL}/vectors/delete").mock(
        return_value=httpx.Response(200, json={})
    )
    await index.delete(ids=["vec-1"])
    await index.delete(delete_all=True)
    await index.delete(filter=FILTER)

    bodies = [json.loads(call.request.content) for call in route.calls]
    assert bodies[0]["ids"] == ["vec-1"]
    assert bodies[1]["deleteAll"] is True
    assert bodies[2]["filter"] == FILTER


async def test_delete_all_false_is_not_a_selector(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """``delete_all=False`` is the default, not a third mode, so ids stay legal alongside it."""
    route = respx_mock.post(f"{BASE_URL}/vectors/delete").mock(
        return_value=httpx.Response(200, json={})
    )
    await index.delete(ids=["vec-1"], delete_all=False)

    assert route.called


@pytest.mark.parametrize(
    "limit",
    [pytest.param(1, id="lower_bound"), pytest.param(LIST_LIMIT_MAX, id="upper_bound")],
)
async def test_list_limit_bounds_are_inclusive(
    index: AsyncIndex, limit: int, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.get(url__startswith=f"{BASE_URL}/vectors/list").mock(
        return_value=httpx.Response(200, json=_list_response())
    )
    await index.list_paginated(limit=limit)

    assert route.calls.last.request.url.params["limit"] == str(limit)


@pytest.mark.parametrize(
    "limit",
    [pytest.param(1, id="lower_bound"), pytest.param(FBM_LIMIT_MAX, id="upper_bound")],
)
async def test_fetch_by_metadata_limit_bounds_are_inclusive(
    index: AsyncIndex, limit: int, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{BASE_URL}/vectors/fetch_by_metadata").mock(
        return_value=httpx.Response(200, json=_fetch_response())
    )
    await index.fetch_by_metadata(filter=FILTER, limit=limit)

    body = json.loads(route.calls.last.request.content)
    assert body["limit"] == limit


async def test_empty_list_prefix_is_accepted_and_sent(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """``^[\\x01-\\x7F]*$`` — unlike an ID, the prefix may be empty; it matches everything."""
    route = respx_mock.get(url__startswith=f"{BASE_URL}/vectors/list").mock(
        return_value=httpx.Response(200, json=_list_response())
    )
    await index.list_paginated(prefix="")

    assert route.calls.last.request.url.params["prefix"] == ""


async def test_list_prefix_at_length_limit_is_accepted(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.get(url__startswith=f"{BASE_URL}/vectors/list").mock(
        return_value=httpx.Response(200, json=_list_response())
    )
    await index.list_paginated(prefix="a" * PREFIX_MAX)

    assert route.called


async def test_query_accepts_an_empty_filter(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """``QueryRequest.filter`` has no ``minProperties``; tightening it would exceed the server."""
    route = respx_mock.post(f"{BASE_URL}/query").mock(
        return_value=httpx.Response(200, json=_query_response())
    )
    await index.query(top_k=1, vector=VECTOR, filter={})

    assert route.called


async def test_describe_index_stats_forwards_a_non_empty_filter(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """Whether filtering is supported depends on the index, which the client cannot know."""
    route = respx_mock.post(f"{BASE_URL}/describe_index_stats").mock(
        return_value=httpx.Response(200, json={"namespaces": {}, "totalVectorCount": 0})
    )
    await index.describe_index_stats(filter=FILTER)

    assert json.loads(route.calls.last.request.content)["filter"] == FILTER


async def test_describe_index_stats_surfaces_the_server_rejection_text(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """Serverless and Starter 4xx a non-empty filter; the body text has to reach the caller."""
    message = (
        "Serverless and Starter indexes do not support describing index stats "
        "with metadata filtering."
    )
    respx_mock.post(f"{BASE_URL}/describe_index_stats").mock(
        return_value=httpx.Response(400, json={"code": 3, "message": message, "details": []})
    )
    with pytest.raises(ApiError) as excinfo:
        await index.describe_index_stats(filter=FILTER)

    assert excinfo.value.status_code == 400
    assert message in str(excinfo.value)


async def test_describe_index_stats_accepts_an_empty_filter(
    index: AsyncIndex, respx_mock: respx.MockRouter
) -> None:
    """The backend only rejects a *non-empty* filter, so an empty one must not be blocked."""
    route = respx_mock.post(f"{BASE_URL}/describe_index_stats").mock(
        return_value=httpx.Response(200, json={"namespaces": {}, "totalVectorCount": 0})
    )
    await index.describe_index_stats(filter={})

    assert route.called


@pytest.mark.parametrize(
    ("method", "path", "response", "case_id"),
    [
        pytest.param("POST", "/query", _query_response(), "query", id="queryVectors"),
        pytest.param("GET", "/vectors/fetch", _fetch_response(), "fetch", id="fetchVectors"),
        pytest.param(
            "POST",
            "/vectors/fetch_by_metadata",
            _fetch_response(),
            "fetch_by_metadata",
            id="fetch_vectors_by_metadata",
        ),
        pytest.param("POST", "/vectors/delete", {}, "delete", id="deleteVectors"),
        pytest.param("POST", "/vectors/update", {}, "update", id="updateVector"),
        pytest.param("GET", "/vectors/list", _list_response(), "list_paginated", id="listVectors"),
        pytest.param(
            "POST",
            "/describe_index_stats",
            {"namespaces": {}, "totalVectorCount": 0},
            "describe_index_stats",
            id="describeIndexStats",
        ),
    ],
)
async def test_api_version_header_on_every_vector_op(
    index: AsyncIndex,
    method: str,
    path: str,
    response: dict[str, Any],
    case_id: str,
    respx_mock: respx.MockRouter,
) -> None:
    route = respx_mock.request(method, url__startswith=f"{BASE_URL}{path}").mock(
        return_value=httpx.Response(200, json=response)
    )
    await ACCEPTED_INVOCATIONS[case_id](index)

    assert route.calls.last.request.headers["X-Pinecone-Api-Version"] == DATA_PLANE_API_VERSION
    assert (
        DATA_PLANE_API_VERSION == "2026-10"
    )  # sdk-lint: allow api-version-literal - pinned on purpose


@pytest.fixture(scope="module")
def property_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """One event loop for every Hypothesis example below.

    ``asyncio.run`` builds and tears a loop down per example, which is setup
    rather than anything these properties assert.
    """
    loop = asyncio.new_event_loop()
    yield loop
    # asyncio.run() does this for the loop it owns; a hand-rolled loop has to do
    # it too, or the last example's response iterators are collected after the
    # loop is gone and each one reports an un-awaited aclose().
    loop.run_until_complete(loop.shutdown_asyncgens())
    loop.close()


@pytest.fixture(scope="module")
def property_index(
    property_loop: asyncio.AbstractEventLoop, hermetic_pinecone_env_module: None
) -> Iterator[AsyncIndex]:
    """One client shared by every Hypothesis example below.

    ``AsyncIndex`` defers its ``httpx.AsyncClient`` to the first request, and
    building that transport parses the CA bundle into a fresh
    ``ssl.SSLContext`` — more work than any property here asserts. This fixture
    forces that build, so it lands in setup rather than in whichever example
    runs first under the default 200 ms deadline. respx intercepts at the
    transport, so a client built outside the example is still mocked and no
    example opens a socket.

    The transport is built on ``property_loop``, the loop the examples run on,
    so the ``AsyncClient`` belongs to it; driving a client from ``asyncio.run``
    instead raises a cross-loop ``RuntimeError`` rather than hanging. The
    fixture takes ``hermetic_pinecone_env_module`` so the ``PINECONE_*`` scrub
    runs before the client is built: module-scoped fixtures are set up before
    the function-scoped scrub, and a client built ahead of it bakes the
    developer's ambient variables into every example.
    """
    client = AsyncIndex(host=INDEX_HOST, api_key="test-key")

    async def build_transport() -> None:
        client._http._ensure_client()

    property_loop.run_until_complete(build_transport())
    yield client
    property_loop.run_until_complete(client.close())


_legal_chars = st.characters(min_codepoint=1, max_codepoint=127)
_legal_ids = st.text(alphabet=_legal_chars, min_size=1, max_size=ID_MAX)
_illegal_ids = st.one_of(
    st.just(""),
    st.text(alphabet=_legal_chars, min_size=ID_MAX + 1, max_size=ID_MAX + 40),
    st.text(alphabet=st.characters(min_codepoint=128), min_size=1, max_size=20),
    st.text(alphabet=_legal_chars, max_size=20).map(lambda s: s + "\x00"),
)


@given(vector_id=_legal_ids)
def test_every_legal_id_passes_fetch_validation(
    property_index: AsyncIndex, property_loop: asyncio.AbstractEventLoop, vector_id: str
) -> None:
    async def check() -> None:
        with respx.mock(assert_all_called=False) as mock:
            route = mock.get(url__startswith=f"{BASE_URL}/vectors/fetch").mock(
                return_value=httpx.Response(200, json=_fetch_response())
            )
            await property_index.fetch(ids=[vector_id])
            assert route.called

    property_loop.run_until_complete(check())


@given(vector_id=_illegal_ids)
def test_every_illegal_id_is_rejected_before_http(
    property_index: AsyncIndex, property_loop: asyncio.AbstractEventLoop, vector_id: str
) -> None:
    async def check() -> None:
        with respx.mock as mock:
            with pytest.raises(ValidationError):
                await property_index.fetch(ids=[vector_id])
            with pytest.raises(ValidationError):
                await property_index.delete(ids=[vector_id])
            assert not mock.calls

    property_loop.run_until_complete(check())


@given(prefix=st.text(alphabet=_legal_chars, max_size=PREFIX_MAX))
def test_every_legal_prefix_passes_list_validation(
    property_index: AsyncIndex, property_loop: asyncio.AbstractEventLoop, prefix: str
) -> None:
    async def check() -> None:
        with respx.mock(assert_all_called=False) as mock:
            route = mock.get(url__startswith=f"{BASE_URL}/vectors/list").mock(
                return_value=httpx.Response(200, json=_list_response())
            )
            await property_index.list_paginated(prefix=prefix)
            assert route.called

    property_loop.run_until_complete(check())


@given(limit=st.integers(min_value=1, max_value=LIST_LIMIT_MAX))
def test_every_legal_list_limit_passes_validation(
    property_index: AsyncIndex, property_loop: asyncio.AbstractEventLoop, limit: int
) -> None:
    async def check() -> None:
        with respx.mock as mock:
            mock.get(url__startswith=f"{BASE_URL}/vectors/list").mock(
                return_value=httpx.Response(200, json=_list_response())
            )
            await property_index.list_paginated(limit=limit)

    property_loop.run_until_complete(check())


@given(
    limit=st.one_of(
        st.integers(max_value=0), st.integers(min_value=LIST_LIMIT_MAX + 1, max_value=10**6)
    )
)
def test_every_illegal_list_limit_is_rejected_before_http(
    property_index: AsyncIndex, property_loop: asyncio.AbstractEventLoop, limit: int
) -> None:
    async def check() -> None:
        with respx.mock as mock:
            with pytest.raises(
                ValidationError, match=f"limit must be between 1 and {LIST_LIMIT_MAX}"
            ):
                await property_index.list_paginated(limit=limit)
            assert not mock.calls

    property_loop.run_until_complete(check())


@given(has_vector=st.booleans(), has_id=st.booleans(), has_sparse=st.booleans())
def test_query_selectors_match_the_spec_truth_table(
    property_index: AsyncIndex,
    property_loop: asyncio.AbstractEventLoop,
    has_vector: bool,
    has_id: bool,
    has_sparse: bool,
) -> None:
    """Randomized presence combinations must land exactly on 2026-07's anyOf/not."""
    spec_allows = (has_vector or has_id or has_sparse) and not (
        has_id and (has_vector or has_sparse)
    )

    async def check() -> None:
        with respx.mock(assert_all_called=False) as mock:
            route = mock.post(f"{BASE_URL}/query").mock(
                return_value=httpx.Response(200, json=_query_response())
            )
            kwargs = query_kwargs(has_vector, has_id, has_sparse)
            if spec_allows:
                await property_index.query(**kwargs)
                assert route.called
            else:
                with pytest.raises(ValidationError):
                    await property_index.query(**kwargs)
                assert not mock.calls

    property_loop.run_until_complete(check())


@given(
    values=st.one_of(st.none(), st.just(VECTOR)),
    sparse_values=st.one_of(st.none(), st.just(SPARSE)),
)
def test_update_by_filter_rejects_any_vector_payload(
    property_index: AsyncIndex,
    property_loop: asyncio.AbstractEventLoop,
    values: list[float] | None,
    sparse_values: dict[str, Any] | None,
) -> None:
    """A by-filter update accepts metadata and nothing else, whichever value form is passed."""
    carries_vector_data = values is not None or sparse_values is not None

    async def check() -> None:
        with respx.mock(assert_all_called=False) as mock:
            route = mock.post(f"{BASE_URL}/vectors/update").mock(
                return_value=httpx.Response(200, json={"matchedRecords": 1})
            )
            if carries_vector_data:
                with pytest.raises(ValidationError, match="metadata-only"):
                    await property_index.update(
                        filter=FILTER, values=values, sparse_values=sparse_values
                    )
                assert not mock.calls
            else:
                await property_index.update(filter=FILTER, set_metadata={"year": 2020})
                assert route.called

    property_loop.run_until_complete(check())
