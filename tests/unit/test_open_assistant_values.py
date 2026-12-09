"""Assistant regions and operation filters the SDK does not list reach the wire as given.

The spec's request enums are open, so the server, not the SDK, decides whether
a region, operation type or status it added after this release is valid. Blank
values are still refused before any request.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone.async_client.assistants import AsyncAssistants
from pinecone.client.assistants import Assistants
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError
from tests.factories import make_assistant_response

BASE_URL = "https://api.test.pinecone.io"
DATA_HOST = "https://prod-1-data.ke.pinecone.io"


@respx.mock
def test_assistant_create_sends_an_unknown_region() -> None:
    route = respx.post(f"{BASE_URL}/assistant/assistants").mock(
        return_value=httpx.Response(200, json=make_assistant_response(status="Initializing"))
    )

    Assistants(config=PineconeConfig(api_key="k", host=BASE_URL)).create(
        name="bot", region="apac", timeout=-1
    )

    assert json.loads(route.calls.last.request.content)["region"] == "apac"


@respx.mock
async def test_async_assistant_create_sends_an_unknown_region() -> None:
    route = respx.post(f"{BASE_URL}/assistant/assistants").mock(
        return_value=httpx.Response(200, json=make_assistant_response(status="Initializing"))
    )

    client = AsyncAssistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        await client.create(name="bot", region="apac", timeout=-1)
    finally:
        await client.close()

    assert json.loads(route.calls.last.request.content)["region"] == "apac"


def test_assistant_create_refuses_a_blank_region() -> None:
    with respx.mock:
        route = respx.post(f"{BASE_URL}/assistant/assistants")
        with pytest.raises(PineconeValueError, match="region"):
            Assistants(config=PineconeConfig(api_key="k", host=BASE_URL)).create(
                name="bot", region="", timeout=-1
            )
        assert route.call_count == 0


def _mock_assistant_host() -> None:
    respx.get(f"{BASE_URL}/assistant/assistants/bot").mock(
        return_value=httpx.Response(200, json=make_assistant_response(name="bot", host=DATA_HOST))
    )


@respx.mock
def test_list_operations_sends_unknown_filters() -> None:
    _mock_assistant_host()
    route = respx.get(f"{DATA_HOST}/assistant/operations/bot").mock(
        return_value=httpx.Response(200, json={"operations": []})
    )

    client = Assistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        client.list_operations_page(
            assistant_name="bot", operation_type="reindex_file", status="Queued"
        )
    finally:
        client.close()

    params = route.calls.last.request.url.params
    assert params["operation_type"] == "reindex_file"
    assert params["status"] == "Queued"


@respx.mock
async def test_async_list_operations_sends_unknown_filters() -> None:
    _mock_assistant_host()
    route = respx.get(f"{DATA_HOST}/assistant/operations/bot").mock(
        return_value=httpx.Response(200, json={"operations": []})
    )

    client = AsyncAssistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        await client.list_operations_page(
            assistant_name="bot", operation_type="reindex_file", status="Queued"
        )
    finally:
        await client.close()

    params = route.calls.last.request.url.params
    assert params["operation_type"] == "reindex_file"
    assert params["status"] == "Queued"


def test_list_operations_refuses_a_blank_filter() -> None:
    client = Assistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        with pytest.raises(PineconeValueError, match="status"):
            client.list_operations_page(assistant_name="bot", status="")
    finally:
        client.close()


@respx.mock
def test_legacy_create_assistant_sends_an_unknown_region() -> None:
    route = respx.post(f"{BASE_URL}/assistant/assistants").mock(
        return_value=httpx.Response(200, json=make_assistant_response(status="Initializing"))
    )

    Assistants(config=PineconeConfig(api_key="k", host=BASE_URL)).create_assistant(
        assistant_name="bot", region="apac", timeout=-1
    )

    assert json.loads(route.calls.last.request.content)["region"] == "apac"


@respx.mock
async def test_async_legacy_create_assistant_sends_an_unknown_region() -> None:
    route = respx.post(f"{BASE_URL}/assistant/assistants").mock(
        return_value=httpx.Response(200, json=make_assistant_response(status="Initializing"))
    )

    client = AsyncAssistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        await client.create_assistant(assistant_name="bot", region="apac", timeout=-1)
    finally:
        await client.close()

    assert json.loads(route.calls.last.request.content)["region"] == "apac"


async def test_async_assistant_create_refuses_a_blank_region() -> None:
    with respx.mock:
        route = respx.post(f"{BASE_URL}/assistant/assistants")
        client = AsyncAssistants(config=PineconeConfig(api_key="k", host=BASE_URL))
        try:
            with pytest.raises(PineconeValueError, match="region"):
                await client.create(name="bot", region="  ", timeout=-1)
        finally:
            await client.close()
        assert route.call_count == 0


def test_assistant_create_refuses_a_non_string_region() -> None:
    with respx.mock:
        route = respx.post(f"{BASE_URL}/assistant/assistants")
        with pytest.raises(PineconeTypeError, match="region must be a string, got int"):
            Assistants(config=PineconeConfig(api_key="k", host=BASE_URL)).create(
                name="bot",
                region=1,  # type: ignore[arg-type]
                timeout=-1,
            )
        assert route.call_count == 0


@pytest.mark.parametrize("param", ["operation_type", "status"])
def test_list_operations_refuses_a_non_string_filter(param: str) -> None:
    client = Assistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        filters: dict[str, Any] = {param: 1}
        with pytest.raises(PineconeTypeError, match=f"{param} must be a string, got int"):
            client.list_operations_page(assistant_name="bot", **filters)
    finally:
        client.close()


@pytest.mark.parametrize("param", ["operation_type", "status"])
async def test_async_list_operations_refuses_a_blank_filter(param: str) -> None:
    client = AsyncAssistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        filters: dict[str, Any] = {param: ""}
        with pytest.raises(PineconeValueError, match=param):
            await client.list_operations_page(assistant_name="bot", **filters)
    finally:
        await client.close()


def test_list_operations_paginator_refuses_a_blank_filter_on_first_fetch() -> None:
    client = Assistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        paginator = client.list_operations(assistant_name="bot", status="")
        with pytest.raises(PineconeValueError, match="status"):
            paginator.to_list()
    finally:
        client.close()


async def test_async_list_operations_paginator_refuses_a_blank_filter_on_first_fetch() -> None:
    client = AsyncAssistants(config=PineconeConfig(api_key="k", host=BASE_URL))
    try:
        paginator = client.list_operations(assistant_name="bot", operation_type="")
        with pytest.raises(PineconeValueError, match="operation_type"):
            await paginator.to_list()
    finally:
        await client.close()
