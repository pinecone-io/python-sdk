"""Assistant waits stop at their deadline and reject an invalid timeout, on either client."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import pinecone._internal.indexes_helpers as indexes_helpers
import pinecone.async_client.assistants as async_assistants
import pinecone.client.assistants as sync_assistants
from pinecone._internal.config import PineconeConfig
from pinecone.errors.exceptions import PineconeTimeoutError, PineconeValueError
from pinecone.models.assistant.model import AssistantModel
from pinecone.models.assistant.operation import OperationModel

WAITS: dict[str, tuple[float, Callable[[Any, float], Any], str]] = {
    "file operation": (
        7,
        lambda ns, timeout: ns.delete_file(assistant_name="a", file_id="f", timeout=timeout),
        "did not finish within 7s",
    ),
    "delete": (
        6,
        lambda ns, timeout: ns.delete(name="a", timeout=timeout),
        "Assistant 'a' still exists after 6s",
    ),
    "create": (
        1.2,
        lambda ns, timeout: ns.create(name="a", timeout=timeout),
        "Assistant 'a' not ready after 1.2s",
    ),
}

ENTRY_POINTS: dict[str, Callable[[Any, float], Any]] = {
    "create": lambda ns, timeout: ns.create(name="a", timeout=timeout),
    "delete": lambda ns, timeout: ns.delete(name="a", timeout=timeout),
    "upload_file": lambda ns, timeout: ns.upload_file(
        assistant_name="a", file_path=__file__, file_id="f", timeout=timeout
    ),
    "delete_file": lambda ns, timeout: ns.delete_file(
        assistant_name="a", file_id="f", timeout=timeout
    ),
}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    clock = FakeClock()
    for module in (indexes_helpers, sync_assistants, async_assistants):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(async_assistants, "asyncio", SimpleNamespace(sleep=clock.async_sleep))
    return clock


def _never_finishing(namespace: type, mock: type[MagicMock]) -> Any:
    assistants = namespace(config=PineconeConfig(api_key="k", host="https://api.test"))
    http = mock()
    http.get.return_value = SimpleNamespace(content=b"{}")
    adapter = MagicMock()
    adapter.to_assistant.side_effect = lambda _: AssistantModel(name="a", status="Initializing")
    operation = OperationModel(operation_id="o", status="Processing")
    adapter.to_operation.return_value = operation
    assistants._http = http
    assistants._adapter = adapter
    assistants._data_plane_http = mock(return_value=http)
    assistants.describe_operation = mock(return_value=operation)
    return assistants


@pytest.mark.parametrize("wait", WAITS)
@pytest.mark.parametrize(
    ("namespace", "mock"),
    [(sync_assistants.Assistants, MagicMock), (async_assistants.AsyncAssistants, AsyncMock)],
    ids=["sync", "async"],
)
async def test_a_wait_gives_up_at_its_deadline(
    clock: FakeClock, namespace: type, mock: type[MagicMock], wait: str
) -> None:
    timeout, call, message = WAITS[wait]

    async def run() -> None:
        result = call(_never_finishing(namespace, mock), timeout)
        if inspect.isawaitable(result):
            await result

    with pytest.raises(PineconeTimeoutError, match=message):
        await run()
    assert clock.now == pytest.approx(timeout)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize(
    ("namespace", "mock"),
    [(sync_assistants.Assistants, MagicMock), (async_assistants.AsyncAssistants, AsyncMock)],
    ids=["sync", "async"],
)
async def test_a_negative_timeout_is_rejected_before_any_request(
    namespace: type, mock: type[MagicMock], entry_point: str
) -> None:
    assistants = _never_finishing(namespace, mock)

    async def run() -> None:
        result = ENTRY_POINTS[entry_point](assistants, -5)
        if inspect.isawaitable(result):
            await result

    with pytest.raises(PineconeValueError, match=r"timeout must be None .* got -5"):
        await run()
    assert assistants._http.mock_calls == []
    assistants._data_plane_http.assert_not_called()
