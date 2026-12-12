"""The file-operation wait returns only on ``Completed``.

A status the SDK does not know is not a finished operation, so the wait keeps
polling until ``Completed`` or ``Failed``.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from pinecone._internal.config import PineconeConfig
from pinecone.async_client.assistants import AsyncAssistants
from pinecone.client.assistants import Assistants
from pinecone.errors.exceptions import PineconeError
from pinecone.models.assistant.operation import OperationModel


def _op(status: str) -> OperationModel:
    return OperationModel(operation_id="op-1", status=status, operation_type="upload_file")


def test_sync_wait_keeps_polling_an_unknown_status() -> None:
    client = Assistants(config=PineconeConfig(api_key="k", host="https://api.example.invalid"))
    try:
        client.describe_operation = MagicMock(  # type: ignore[method-assign]
            side_effect=[_op("Queued"), _op("Succeeded"), _op("Processing"), _op("Completed")]
        )
        result = client._poll_operation_until_done(
            "bot", "op-1", None, action="Upload", poll_interval=0
        )
    finally:
        client.close()
    assert result.status == "Completed"
    assert client.describe_operation.call_count == 4


def test_sync_wait_raises_on_failed() -> None:
    client = Assistants(config=PineconeConfig(api_key="k", host="https://api.example.invalid"))
    try:
        client.describe_operation = MagicMock(  # type: ignore[method-assign]
            side_effect=[_op("Queued"), _op("Failed")]
        )
        with pytest.raises(PineconeError):
            client._poll_operation_until_done("bot", "op-1", None, action="Upload", poll_interval=0)
    finally:
        client.close()


async def test_async_wait_keeps_polling_an_unknown_status() -> None:
    client = AsyncAssistants(config=PineconeConfig(api_key="k", host="https://api.example.invalid"))
    try:
        client.describe_operation = AsyncMock(  # type: ignore[method-assign]
            side_effect=[_op("Queued"), _op("Succeeded"), _op("Processing"), _op("Completed")]
        )
        result = await client._poll_operation_until_done(
            "bot", "op-1", None, action="Upload", poll_interval=0
        )
    finally:
        await client.close()
    assert result.status == "Completed"
    assert client.describe_operation.await_count == 4


async def test_async_wait_raises_on_failed() -> None:
    client = AsyncAssistants(config=PineconeConfig(api_key="k", host="https://api.example.invalid"))
    try:
        client.describe_operation = AsyncMock(  # type: ignore[method-assign]
            side_effect=[_op("Queued"), _op("Failed")]
        )
        with pytest.raises(PineconeError):
            await client._poll_operation_until_done(
                "bot", "op-1", None, action="Upload", poll_interval=0
            )
    finally:
        await client.close()
