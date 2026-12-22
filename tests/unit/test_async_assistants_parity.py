"""Sync/async parity for the assistant control-plane and evaluation surface.

Now that ``Assistants`` and ``AsyncAssistants`` speak one
``ASSISTANT_API_VERSION`` against the same handlers, the two
clients differ only in ``await``. These tests hold them to identical exception
types and messages for the failures a caller can trigger.

``tests/unit/architecture/test_client_parity.py`` compares the signatures.

Follows the pattern of ``tests/unit/preview/test_async_parity.py``.
"""

from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone.async_client.assistants import AsyncAssistants
from pinecone.client.assistants import Assistants
from pinecone.errors.exceptions import NotFoundError, PineconeError, PineconeValueError
from tests.factories import make_assistant_response

BASE_URL = "https://api.test.pinecone.io"


@pytest.fixture
def sync_assistants() -> Assistants:
    return Assistants(config=PineconeConfig(api_key="test-key", host=BASE_URL))


@pytest.fixture
def async_assistants() -> AsyncAssistants:
    return AsyncAssistants(config=PineconeConfig(api_key="test-key", host=BASE_URL))


@pytest.mark.parametrize("method_name", ["create", "delete", "describe", "update"])
async def test_missing_name_error_parity(
    method_name: str, sync_assistants: Assistants, async_assistants: AsyncAssistants
) -> None:
    with pytest.raises(PineconeValueError) as sync_exc:
        getattr(sync_assistants, method_name)()
    with pytest.raises(PineconeValueError) as async_exc:
        await getattr(async_assistants, method_name)()

    assert type(sync_exc.value) is type(async_exc.value)
    assert str(sync_exc.value) == str(async_exc.value)


async def test_empty_update_error_parity(
    sync_assistants: Assistants, async_assistants: AsyncAssistants
) -> None:
    """update() with neither field refuses on both transports with one message."""
    with pytest.raises(PineconeValueError) as sync_exc:
        sync_assistants.update(name="test-assistant")
    with pytest.raises(PineconeValueError) as async_exc:
        await async_assistants.update(name="test-assistant")

    assert type(sync_exc.value) is type(async_exc.value)
    assert str(sync_exc.value) == str(async_exc.value)


@pytest.mark.parametrize("status", ["Failed", "InitializationFailed"])
@respx.mock
async def test_delete_terminal_state_error_parity(
    status: str, sync_assistants: Assistants, async_assistants: AsyncAssistants
) -> None:
    """A delete parked in a terminal failure state reports identically on both."""
    respx.delete(f"{BASE_URL}/assistant/assistants/stuck-assistant").mock(
        return_value=httpx.Response(204),
    )
    respx.get(f"{BASE_URL}/assistant/assistants/stuck-assistant").mock(
        return_value=httpx.Response(
            200, json=make_assistant_response(name="stuck-assistant", status=status)
        ),
    )

    with (
        patch("pinecone.client.assistants.time.sleep"),
        pytest.raises(PineconeError) as sync_exc,
    ):
        sync_assistants.delete(name="stuck-assistant")
    with (
        patch("pinecone.async_client.assistants.asyncio.sleep"),
        pytest.raises(PineconeError) as async_exc,
    ):
        await async_assistants.delete(name="stuck-assistant")

    assert type(sync_exc.value) is type(async_exc.value)
    assert str(sync_exc.value) == str(async_exc.value)


@respx.mock
async def test_describe_not_found_error_parity(
    sync_assistants: Assistants, async_assistants: AsyncAssistants
) -> None:
    respx.get(f"{BASE_URL}/assistant/assistants/missing-assistant").mock(
        return_value=httpx.Response(404, json={"error": {"code": "NOT_FOUND"}, "status": 404}),
    )

    with pytest.raises(NotFoundError) as sync_exc:
        sync_assistants.describe(name="missing-assistant")
    with pytest.raises(NotFoundError) as async_exc:
        await async_assistants.describe(name="missing-assistant")

    assert type(sync_exc.value) is type(async_exc.value)
    assert str(sync_exc.value) == str(async_exc.value)
