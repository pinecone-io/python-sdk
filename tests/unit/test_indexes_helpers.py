"""Unit tests for index helper functions."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from pinecone._internal.indexes_helpers import (
    _normalize_schema,
    async_poll_index_until_ready,
    build_integrated_body,
    poll_index_until_ready,
)
from pinecone.errors.exceptions import IndexInitFailedError, IndexTerminatedError
from pinecone.models.indexes.deployment import ManagedDeployment
from pinecone.models.indexes.index import IndexModel, IndexStatus
from pinecone.models.indexes.schema import DenseVectorField, IndexSchema
from pinecone.models.indexes.specs import EmbedConfig, IntegratedSpec


def _make_integrated_spec() -> IntegratedSpec:
    return IntegratedSpec(
        cloud="aws",
        region="us-east-1",
        embed=EmbedConfig(model="multilingual-e5-large", field_map={"text": "body"}),
    )


def test_build_integrated_body_includes_schema() -> None:
    body = build_integrated_body(
        name="my-index",
        spec=_make_integrated_spec(),
        deletion_protection="disabled",
        tags=None,
        schema={"body": {"type": "str"}},
    )
    assert body["schema"] == {"fields": {"body": {"type": "str"}}}


def test_build_integrated_body_schema_absent_when_none() -> None:
    body = build_integrated_body(
        name="my-index",
        spec=_make_integrated_spec(),
        deletion_protection="disabled",
        tags=None,
        schema=None,
    )
    assert "schema" not in body


def test_build_integrated_body_includes_read_capacity() -> None:
    rc = {"mode": "OnDemand"}
    body = build_integrated_body(
        name="my-index",
        spec=_make_integrated_spec(),
        deletion_protection="disabled",
        tags=None,
        read_capacity=rc,
    )
    assert body["read_capacity"] == rc


def test_build_integrated_body_read_capacity_absent_when_none() -> None:
    body = build_integrated_body(
        name="my-index",
        spec=_make_integrated_spec(),
        deletion_protection="disabled",
        tags=None,
        read_capacity=None,
    )
    assert "read_capacity" not in body


def test_build_integrated_body_embed_dimension_included() -> None:
    """EmbedConfig.dimension must be sent when set."""
    spec = IntegratedSpec(
        cloud="aws",
        region="us-east-1",
        embed=EmbedConfig(
            model="multilingual-e5-large",
            field_map={"text": "body"},
            dimension=768,
        ),
    )
    body = build_integrated_body(
        name="test-integrated",
        spec=spec,
        deletion_protection="disabled",
        tags=None,
    )
    assert body["embed"]["dimension"] == 768


def test_build_integrated_body_embed_dimension_absent_when_none() -> None:
    """embed.dimension must be absent when not set."""
    spec = IntegratedSpec(
        cloud="aws",
        region="us-east-1",
        embed=EmbedConfig(model="multilingual-e5-large", field_map={"text": "body"}),
    )
    body = build_integrated_body(
        name="test-integrated",
        spec=spec,
        deletion_protection="disabled",
        tags=None,
    )
    assert "dimension" not in body["embed"]


# _normalize_schema unit tests


def test_normalize_schema_wraps_bare_fields_map() -> None:
    result = _normalize_schema({"genre": {"filterable": True}})
    assert result == {"fields": {"genre": {"filterable": True}}}


def test_normalize_schema_passes_through_already_wrapped() -> None:
    wrapped = {"fields": {"genre": {"filterable": True}}}
    result = _normalize_schema(wrapped)
    assert result == {"fields": {"genre": {"filterable": True}}}


# Integrated schema round-trip tests


def test_build_integrated_body_method_schema_bare_input_gets_wrapped() -> None:
    body = build_integrated_body(
        name="my-index",
        spec=_make_integrated_spec(),
        deletion_protection="disabled",
        tags=None,
        schema={"genre": {"filterable": True}},
    )
    assert body["schema"] == {"fields": {"genre": {"filterable": True}}}


# poll_index_until_ready terminal-state tests


def _make_index(state: str, ready: bool = False) -> IndexModel:
    return IndexModel(
        name="test-index",
        host="test-index.svc.pinecone.io",
        schema=IndexSchema(fields={"embedding": DenseVectorField(dimension=1536, metric="cosine")}),
        deployment=ManagedDeployment(cloud="aws", region="us-east-1"),
        status=IndexStatus(ready=ready, state=state),
        deletion_protection="disabled",
        tags=None,
    )


def test_poll_index_until_ready_raises_on_terminating() -> None:
    describe_fn = MagicMock(return_value=_make_index("Terminating"))
    with pytest.raises(IndexTerminatedError) as exc_info:
        poll_index_until_ready(describe_fn, "test-index", timeout=10)
    assert exc_info.value.state == "Terminating"
    assert exc_info.value.name == "test-index"
    assert "pc.indexes.describe(name='test-index')" in str(exc_info.value)


def test_poll_index_until_ready_raises_on_disabled() -> None:
    describe_fn = MagicMock(return_value=_make_index("Disabled"))
    with pytest.raises(IndexTerminatedError) as exc_info:
        poll_index_until_ready(describe_fn, "test-index", timeout=10)
    assert exc_info.value.state == "Disabled"
    assert exc_info.value.name == "test-index"


def test_poll_index_until_ready_still_raises_on_initialization_failed() -> None:
    describe_fn = MagicMock(return_value=_make_index("InitializationFailed"))
    with pytest.raises(IndexInitFailedError):
        poll_index_until_ready(describe_fn, "test-index", timeout=10)


def test_poll_index_until_ready_returns_on_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pinecone._internal.indexes_helpers.time.sleep", lambda *_: None)
    ready_index = _make_index("Ready", ready=True)
    describe_fn = MagicMock(return_value=ready_index)
    result = poll_index_until_ready(describe_fn, "test-index", timeout=10)
    assert result.status.ready is True


async def test_async_poll_index_until_ready_raises_on_terminating() -> None:
    describe_fn = AsyncMock(return_value=_make_index("Terminating"))
    with pytest.raises(IndexTerminatedError) as exc_info:
        await async_poll_index_until_ready(describe_fn, "test-index", timeout=10)
    assert exc_info.value.state == "Terminating"
    assert exc_info.value.name == "test-index"
    assert "pc.indexes.describe(name='test-index')" in str(exc_info.value)


async def test_async_poll_index_until_ready_raises_on_disabled() -> None:
    describe_fn = AsyncMock(return_value=_make_index("Disabled"))
    with pytest.raises(IndexTerminatedError) as exc_info:
        await async_poll_index_until_ready(describe_fn, "test-index", timeout=10)
    assert exc_info.value.state == "Disabled"
    assert exc_info.value.name == "test-index"


async def test_async_poll_index_until_ready_still_raises_on_initialization_failed() -> None:
    describe_fn = AsyncMock(return_value=_make_index("InitializationFailed"))
    with pytest.raises(IndexInitFailedError):
        await async_poll_index_until_ready(describe_fn, "test-index", timeout=10)


def test_poll_index_until_ready_raises_on_failed() -> None:
    describe_fn = MagicMock(return_value=_make_index("Failed"))
    with pytest.raises(IndexTerminatedError) as exc_info:
        poll_index_until_ready(describe_fn, "test-index", timeout=None)
    assert exc_info.value.state == "Failed"
    assert describe_fn.call_count == 1


async def test_async_poll_index_until_ready_raises_on_failed() -> None:
    describe_fn = AsyncMock(return_value=_make_index("Failed"))
    with pytest.raises(IndexTerminatedError) as exc_info:
        await async_poll_index_until_ready(describe_fn, "test-index", timeout=None)
    assert exc_info.value.state == "Failed"
    assert describe_fn.await_count == 1


def test_poll_index_until_ready_keeps_polling_unknown_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pinecone._internal.indexes_helpers.time.sleep", lambda *_: None)
    describe_fn = MagicMock(
        side_effect=[_make_index("Rebalancing"), _make_index("Ready", ready=True)]
    )
    result = poll_index_until_ready(describe_fn, "test-index", timeout=None)
    assert result.status.state == "Ready"
    assert describe_fn.call_count == 2


def test_poll_index_until_ready_returns_disabled_reported_ready() -> None:
    describe_fn = MagicMock(return_value=_make_index("Disabled", ready=True))
    result = poll_index_until_ready(describe_fn, "test-index", timeout=None)
    assert result.status.state == "Disabled"


async def test_async_poll_index_until_ready_keeps_polling_unknown_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(*_: object) -> None:
        return None

    monkeypatch.setattr("pinecone._internal.indexes_helpers.asyncio.sleep", _no_sleep)
    describe_fn = AsyncMock(
        side_effect=[_make_index("Rebalancing"), _make_index("Ready", ready=True)]
    )
    result = await async_poll_index_until_ready(describe_fn, "test-index", timeout=None)
    assert result.status.state == "Ready"
    assert describe_fn.await_count == 2
