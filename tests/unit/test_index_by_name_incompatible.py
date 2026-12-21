"""Opening by name an index this API version can't describe says to pass host=.

Host resolution by name goes through describe, which answers 412
RESOURCE_INCOMPATIBLE_WITH_API_VERSION for such an index, and its list entry
has no host. The data plane still serves the index by host.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone
from pinecone.errors.exceptions import FailedPreconditionError

BASE_URL = "https://api.test.pinecone.io"
NAME = "hidden-index"
INCOMPATIBLE: dict[str, Any] = {
    "error": {
        "code": "FAILED_PRECONDITION",
        "reason": "RESOURCE_INCOMPATIBLE_WITH_API_VERSION",
        "message": f"Index '{NAME}' uses features that API version 2026-10 can't represent.",
        "details": {
            "api_version": "2026-10",
            "preview_api_version": "2026-01.alpha",
        },  # sdk-lint: allow api-version-literal - server error detail fixture
    },
    "status": 412,
}
OTHER_412: dict[str, Any] = {
    "error": {"code": "FAILED_PRECONDITION", "message": "Something else is in the way."},
    "status": 412,
}


def _assert_hint(exc: FailedPreconditionError) -> None:
    assert exc.status_code == 412
    assert exc.reason == "RESOURCE_INCOMPATIBLE_WITH_API_VERSION"
    assert exc.details == {
        "api_version": "2026-10",
        "preview_api_version": "2026-01.alpha",
    }  # sdk-lint: allow api-version-literal - server error detail fixture
    assert "can't represent" in exc.message
    assert exc.message == (
        f"{INCOMPATIBLE['error']['message']} This SDK can't read the configuration of "
        f"index '{NAME}' because settings saved on the index are incompatible with it. "
        "Open the index with pc.index(host=...), using the host shown in the Pinecone "
        "console."
    )
    assert isinstance(exc.__cause__, FailedPreconditionError)


@respx.mock
def test_sync_index_by_name_says_to_pass_host() -> None:
    respx.get(f"{BASE_URL}/indexes/{NAME}").mock(
        return_value=httpx.Response(412, json=INCOMPATIBLE)
    )

    with pytest.raises(FailedPreconditionError) as info:
        Pinecone(api_key="key", host=BASE_URL).index(name=NAME)

    _assert_hint(info.value)


@respx.mock
def test_sync_grpc_index_by_name_says_to_pass_host() -> None:
    respx.get(f"{BASE_URL}/indexes/{NAME}").mock(
        return_value=httpx.Response(412, json=INCOMPATIBLE)
    )

    with pytest.raises(FailedPreconditionError) as info:
        Pinecone(api_key="key", host=BASE_URL).index(name=NAME, grpc=True)

    _assert_hint(info.value)


@respx.mock
async def test_async_index_by_name_says_to_pass_host() -> None:
    respx.get(f"{BASE_URL}/indexes/{NAME}").mock(
        return_value=httpx.Response(412, json=INCOMPATIBLE)
    )

    async with AsyncPinecone(api_key="key", host=BASE_URL) as pc:
        with pytest.raises(FailedPreconditionError) as info:
            await pc.index(name=NAME)

    _assert_hint(info.value)


@respx.mock
def test_another_412_is_raised_unchanged() -> None:
    respx.get(f"{BASE_URL}/indexes/{NAME}").mock(return_value=httpx.Response(412, json=OTHER_412))

    with pytest.raises(FailedPreconditionError) as info:
        Pinecone(api_key="key", host=BASE_URL).index(name=NAME)

    assert info.value.message == "Something else is in the way."
    assert info.value.__cause__ is None
