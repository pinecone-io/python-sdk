"""Enum-like request values this SDK doesn't know are sent as written; the server decides."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx
import pytest
import respx

from pinecone import ApiError, AsyncPinecone, Pinecone, PineconeTypeError
from pinecone._internal.constants import DEFAULT_BASE_URL

BASE = DEFAULT_BASE_URL
SCHEMA = {"fields": {"v": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}}
EMBED = {"model": "multilingual-e5-large", "field_map": {"text": "chunk"}}
SERVERLESS = {"serverless": {"cloud": "aws", "region": "us-east-1"}}
REFUSED = {"error": {"code": "INVALID_ARGUMENT", "message": "not accepted"}, "status": 400}


def _create(**kwargs: Any) -> dict[str, Any]:
    return {"name": "x", "timeout": -1, **kwargs}


CASES: dict[str, tuple[str, str, dict[str, Any], Callable[[dict[str, Any]], Any]]] = {
    "create deletion_protection": (
        "post",
        "/indexes",
        _create(schema=SCHEMA, deletion_protection="locked"),
        lambda body: body["deletion_protection"] == "locked",
    ),
    "create deployment_type": (
        "post",
        "/indexes",
        _create(schema=SCHEMA, deployment={"deployment_type": "edge", "region": "x"}),
        lambda body: body["deployment"] == {"deployment_type": "edge", "region": "x"},
    ),
    "create_for_model deletion_protection": (
        "post",
        "/indexes/create-for-model",
        _create(cloud="aws", region="us-east-1", embed=EMBED, deletion_protection="locked"),
        lambda body: body["deletion_protection"] == "locked",
    ),
    "legacy create metric": (
        "post",
        "/indexes",
        _create(spec=SERVERLESS, dimension=4, metric="hamming"),
        lambda body: body["schema"]["fields"]["_values"]["metric"] == "hamming",
    ),
    "legacy create vector_type": (
        "post",
        "/indexes",
        _create(spec=SERVERLESS, dimension=4, vector_type="binary"),
        lambda body: body["schema"]["fields"]["_values"]["type"] == "binary",
    ),
    "configure deletion_protection": (
        "patch",
        "/indexes/x",
        {"name": "x", "deletion_protection": "locked"},
        lambda body: body["deletion_protection"] == "locked",
    ),
}


def _call(client: Any, case: str) -> Any:
    _method, path, kwargs, _check = CASES[case]
    if path == "/indexes/create-for-model":
        return client.indexes.create_for_model(**kwargs)
    if path == "/indexes/x":
        return client.indexes.configure(**kwargs)
    return client.indexes.create(**kwargs)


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


def _route(router: respx.MockRouter, case: str) -> respx.Route:
    method, path, _kwargs, _check = CASES[case]
    return router.request(method.upper(), f"{BASE}{path}").mock(
        return_value=httpx.Response(400, json=REFUSED)
    )


@pytest.mark.parametrize("case", list(CASES))
def test_the_value_is_sent_and_the_server_answers(pc: Pinecone, case: str) -> None:
    with respx.mock(assert_all_called=False) as router:
        route = _route(router, case)
        with pytest.raises(ApiError) as exc_info:
            _call(pc, case)

    assert exc_info.value.status_code == 400
    assert route.call_count == 1
    assert CASES[case][3](json.loads(route.calls.last.request.content))


@pytest.mark.parametrize("case", list(CASES))
async def test_async_the_value_is_sent_and_the_server_answers(
    apc: AsyncPinecone, case: str
) -> None:
    with respx.mock(assert_all_called=False) as router:
        route = _route(router, case)
        pending = _call(apc, case)
        assert isinstance(pending, Awaitable)
        with pytest.raises(ApiError) as exc_info:
            await pending

    assert exc_info.value.status_code == 400
    assert route.call_count == 1
    assert CASES[case][3](json.loads(route.calls.last.request.content))


TYPE_CASES: dict[str, dict[str, Any]] = {
    "deletion_protection": _create(schema=SCHEMA, deletion_protection=True),
    "deployment_type": _create(schema=SCHEMA, deployment={"deployment_type": 5}),
    "metric": _create(spec=SERVERLESS, dimension=4, metric=1),
    "vector_type": _create(spec=SERVERLESS, dimension=4, vector_type=1),
}


@pytest.mark.parametrize("name", list(TYPE_CASES))
def test_a_value_that_is_not_a_string_is_refused_before_sending(pc: Pinecone, name: str) -> None:
    with respx.mock(assert_all_called=False) as router:
        router.route().mock(return_value=httpx.Response(200, json={}))
        with pytest.raises(PineconeTypeError, match=name):
            pc.indexes.create(**TYPE_CASES[name])
        assert not router.calls


@pytest.mark.parametrize("name", list(TYPE_CASES))
async def test_async_a_value_that_is_not_a_string_is_refused_before_sending(
    apc: AsyncPinecone, name: str
) -> None:
    with respx.mock(assert_all_called=False) as router:
        router.route().mock(return_value=httpx.Response(200, json={}))
        with pytest.raises(PineconeTypeError, match=name):
            await apc.indexes.create(**TYPE_CASES[name])
        assert not router.calls
