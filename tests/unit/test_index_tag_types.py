"""Wrong-typed index tags raise PineconeTypeError naming tags, sync and async."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient
from pinecone.async_client.indexes import AsyncIndexes
from pinecone.client.indexes import Indexes
from pinecone.errors.exceptions import PineconeError, PineconeTypeError
from pinecone.models.indexes.specs import EmbedConfig
from tests.factories import make_index_response

BASE_URL = "https://api.test.pinecone.io"
_SCHEMA = {"fields": {"v": {"type": "dense_vector", "dimension": 2, "metric": "cosine"}}}
_EMBED = EmbedConfig(model="multilingual-e5-large", field_map={"text": "body"})

_BAD_TAGS: list[tuple[Any, str]] = [
    (["prod"], "tags must be a mapping of str to str, got list"),
    ([], "tags must be a mapping of str to str, got list"),
    ("", "tags must be a mapping of str to str, got str"),
    ({"team": 1}, "Tag value for key 'team' must be"),
    ({1: "a"}, "Tag keys must be str, got int"),
]
_BAD_IDS = ["list", "empty-list", "empty-str", "int-value", "int-key"]


@pytest.fixture
def indexes() -> Indexes:
    return Indexes(
        http=HTTPClient(PineconeConfig(api_key="k", host=BASE_URL), CONTROL_PLANE_API_VERSION)
    )


@pytest.fixture
async def async_indexes() -> AsyncGenerator[AsyncIndexes]:
    http = AsyncHTTPClient(PineconeConfig(api_key="k", host=BASE_URL), CONTROL_PLANE_API_VERSION)
    yield AsyncIndexes(http=http)
    await http.close()


def _assert_refused(exc: BaseException, match: str) -> None:
    assert isinstance(exc, PineconeTypeError)
    assert isinstance(exc, TypeError)
    assert isinstance(exc, PineconeError)
    assert match in str(exc)


def _mock_patch() -> respx.Route:
    respx.get(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(200, json=make_index_response())
    )
    return respx.patch(f"{BASE_URL}/indexes/test-index").mock(
        return_value=httpx.Response(200, json=make_index_response())
    )


@pytest.mark.parametrize(("tags", "match"), _BAD_TAGS, ids=_BAD_IDS)
@respx.mock(assert_all_called=False)
def test_create_refuses_wrong_typed_tags(indexes: Indexes, tags: Any, match: str) -> None:
    route = respx.post(f"{BASE_URL}/indexes")
    with pytest.raises(PineconeTypeError) as exc_info:
        indexes.create(name="test-index", schema=_SCHEMA, tags=tags, timeout=-1)
    _assert_refused(exc_info.value, match)
    assert not route.called


@pytest.mark.parametrize(("tags", "match"), _BAD_TAGS, ids=_BAD_IDS)
@respx.mock(assert_all_called=False)
async def test_async_create_refuses_wrong_typed_tags(
    async_indexes: AsyncIndexes, tags: Any, match: str
) -> None:
    route = respx.post(f"{BASE_URL}/indexes")
    with pytest.raises(PineconeTypeError) as exc_info:
        await async_indexes.create(name="test-index", schema=_SCHEMA, tags=tags, timeout=-1)
    _assert_refused(exc_info.value, match)
    assert not route.called


@pytest.mark.parametrize(("tags", "match"), _BAD_TAGS, ids=_BAD_IDS)
@respx.mock(assert_all_called=False)
def test_create_for_model_refuses_wrong_typed_tags(indexes: Indexes, tags: Any, match: str) -> None:
    route = respx.post(f"{BASE_URL}/indexes/create-for-model")
    with pytest.raises(PineconeTypeError) as exc_info:
        indexes.create_for_model(
            name="test-index", cloud="aws", region="us-east-1", embed=_EMBED, tags=tags, timeout=-1
        )
    _assert_refused(exc_info.value, match)
    assert not route.called


@pytest.mark.parametrize(("tags", "match"), _BAD_TAGS, ids=_BAD_IDS)
@respx.mock(assert_all_called=False)
async def test_async_create_for_model_refuses_wrong_typed_tags(
    async_indexes: AsyncIndexes, tags: Any, match: str
) -> None:
    route = respx.post(f"{BASE_URL}/indexes/create-for-model")
    with pytest.raises(PineconeTypeError) as exc_info:
        await async_indexes.create_for_model(
            name="test-index", cloud="aws", region="us-east-1", embed=_EMBED, tags=tags, timeout=-1
        )
    _assert_refused(exc_info.value, match)
    assert not route.called


@pytest.mark.parametrize(("tags", "match"), _BAD_TAGS, ids=_BAD_IDS)
@respx.mock(assert_all_called=False)
def test_configure_refuses_wrong_typed_tags(indexes: Indexes, tags: Any, match: str) -> None:
    route = _mock_patch()
    with pytest.raises(PineconeTypeError) as exc_info:
        indexes.configure("test-index", tags=tags)
    _assert_refused(exc_info.value, match)
    assert not route.called


@pytest.mark.parametrize(("tags", "match"), _BAD_TAGS, ids=_BAD_IDS)
@respx.mock(assert_all_called=False)
async def test_async_configure_refuses_wrong_typed_tags(
    async_indexes: AsyncIndexes, tags: Any, match: str
) -> None:
    route = _mock_patch()
    with pytest.raises(PineconeTypeError) as exc_info:
        await async_indexes.configure("test-index", tags=tags)
    _assert_refused(exc_info.value, match)
    assert not route.called


@respx.mock(assert_all_called=False)
def test_create_refuses_a_none_tag_value(indexes: Indexes) -> None:
    route = respx.post(f"{BASE_URL}/indexes")
    with pytest.raises(PineconeTypeError, match="must be str, got NoneType"):
        indexes.create(name="test-index", schema=_SCHEMA, tags={"team": None}, timeout=-1)  # type: ignore[dict-item]
    assert not route.called
