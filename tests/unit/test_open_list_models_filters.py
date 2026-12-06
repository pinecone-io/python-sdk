"""``list_models`` filter values the SDK does not list reach the wire as given.

The spec's request enums are open, so the server, not the SDK, decides whether
a model type or vector type it added after this release is valid. Blank values
are still refused before any request.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from pinecone.async_client.pinecone import AsyncPinecone
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError
from pinecone.pinecone import Pinecone

BASE_URL = "https://api.test.pinecone.io"


@respx.mock
def test_list_models_sends_unknown_filters() -> None:
    route = respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"models": []})
    )

    Pinecone(api_key="key", host=BASE_URL).inference.list_models(
        type="classify", vector_type="multivector"
    )

    params = route.calls.last.request.url.params
    assert params["type"] == "classify"
    assert params["vector_type"] == "multivector"


@respx.mock
async def test_async_list_models_sends_unknown_filters() -> None:
    route = respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"models": []})
    )

    async with AsyncPinecone(api_key="key", host=BASE_URL) as pc:
        await pc.inference.list_models(type="classify", vector_type="multivector")

    params = route.calls.last.request.url.params
    assert params["type"] == "classify"
    assert params["vector_type"] == "multivector"


def test_list_models_refuses_a_blank_filter() -> None:
    with respx.mock:
        route = respx.get(f"{BASE_URL}/models")
        with pytest.raises(PineconeValueError, match="type"):
            Pinecone(api_key="key", host=BASE_URL).inference.list_models(type="")
        assert route.call_count == 0


@pytest.mark.parametrize("kwargs", [{"type": 1}, {"vector_type": 1}])
def test_list_models_refuses_a_non_string_filter(kwargs: dict[str, object]) -> None:
    with respx.mock:
        route = respx.get(f"{BASE_URL}/models")
        with pytest.raises(PineconeTypeError, match=next(iter(kwargs))):
            Pinecone(api_key="key", host=BASE_URL).inference.list_models(**kwargs)  # type: ignore[arg-type]
        assert route.call_count == 0


@pytest.mark.parametrize("kwargs", [{"type": 1}, {"vector_type": 1}])
async def test_async_list_models_refuses_a_non_string_filter(kwargs: dict[str, object]) -> None:
    with respx.mock:
        route = respx.get(f"{BASE_URL}/models")
        async with AsyncPinecone(api_key="key", host=BASE_URL) as pc:
            with pytest.raises(PineconeTypeError, match=next(iter(kwargs))):
                await pc.inference.list_models(**kwargs)  # type: ignore[arg-type]
        assert route.call_count == 0


def test_list_models_refuses_an_unknown_vector_type_name_without_a_suggestion() -> None:
    with respx.mock:
        route = respx.get(f"{BASE_URL}/models")
        with pytest.raises(PineconeValueError) as excinfo:
            Pinecone(api_key="key", host=BASE_URL).inference.list_models(
                vector_type="VectorType.FOO"
            )
        assert str(excinfo.value) == (
            "vector_type got 'VectorType.FOO', which is not the value of any vector type."
        )
        assert route.call_count == 0
