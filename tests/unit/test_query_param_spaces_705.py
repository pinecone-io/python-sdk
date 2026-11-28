"""Query parameters must encode spaces as %20 rather than + (#705).

In Pinecone, query parameter values like namespace names or vector IDs can contain
spaces (e.g. 'doc 42', 'repro namespace'). The Pinecone data plane treats literal '+'
characters distinctly from spaces. When query parameters were sent through httpx's default
urlencode(quote_via=quote_plus), spaces were encoded as '+' instead of '%20', causing
endpoints like /vectors/fetch and /vectors/list to miss records or namespaces.

These tests verify that query parameters with spaces and plus signs are encoded with
RFC 3986 percent-encoding (%20 for spaces and %2B for pluses) across sync and async clients.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient

BASE_URL = "https://api.test.pinecone.io"


def _sync_http() -> HTTPClient:
    return HTTPClient(PineconeConfig(api_key="key", host=BASE_URL), api_version="2026-07")


def _async_http() -> AsyncHTTPClient:
    return AsyncHTTPClient(PineconeConfig(api_key="key", host=BASE_URL), api_version="2026-07")


class TestSyncSpacesInQueryParams:
    @respx.mock
    def test_get_spaces_in_ids_and_namespaces_encoded_as_percent_20(self) -> None:
        route = respx.get(f"{BASE_URL}/vectors/fetch").mock(
            return_value=httpx.Response(200, json={})
        )
        _sync_http().get(
            "/vectors/fetch",
            params={"ids": ["doc-42", "doc 42", "doc+42"], "namespace": "repro namespace"},
        )
        raw_path = route.calls.last.request.url.raw_path.decode()
        assert "ids=doc%2042" in raw_path
        assert "ids=doc%2B42" in raw_path
        assert "ids=doc-42" in raw_path
        assert "namespace=repro%20namespace" in raw_path
        assert "+" not in raw_path  # Spaces must never be encoded as '+'

        # Ensure httpx still parses params accurately
        call_params = route.calls.last.request.url.params
        assert call_params["namespace"] == "repro namespace"
        assert call_params.get_list("ids") == ["doc-42", "doc 42", "doc+42"]

    @respx.mock
    def test_delete_spaces_encoded_as_percent_20(self) -> None:
        route = respx.delete(f"{BASE_URL}/namespaces").mock(
            return_value=httpx.Response(200, json={})
        )
        _sync_http().delete("/namespaces", params={"namespace": "my namespace"})
        raw_path = route.calls.last.request.url.raw_path.decode()
        assert "namespace=my%20namespace" in raw_path
        assert "namespace=my+namespace" not in raw_path


@pytest.mark.asyncio
class TestAsyncSpacesInQueryParams:
    @respx.mock
    async def test_get_spaces_in_ids_and_namespaces_encoded_as_percent_20(self) -> None:
        route = respx.get(f"{BASE_URL}/vectors/fetch").mock(
            return_value=httpx.Response(200, json={})
        )
        client = _async_http()
        try:
            await client.get(
                "/vectors/fetch",
                params={"ids": ["doc 42", "doc+42"], "namespace": "async namespace"},
            )
        finally:
            await client.close()

        raw_path = route.calls.last.request.url.raw_path.decode()
        assert "ids=doc%2042" in raw_path
        assert "ids=doc%2B42" in raw_path
        assert "namespace=async%20namespace" in raw_path
        assert "+" not in raw_path

    @respx.mock
    async def test_delete_spaces_encoded_as_percent_20(self) -> None:
        route = respx.delete(f"{BASE_URL}/namespaces").mock(
            return_value=httpx.Response(200, json={})
        )
        client = _async_http()
        try:
            await client.delete("/namespaces", params={"namespace": "async namespace"})
        finally:
            await client.close()

        raw_path = route.calls.last.request.url.raw_path.decode()
        assert "namespace=async%20namespace" in raw_path
