"""The ``manual.shards`` deprecation warning names the caller's line on every entry point.

Python's default filters hide a DeprecationWarning attributed to a module other
than ``__main__``, so a warning pointing inside the SDK is one the caller never sees.
"""

from __future__ import annotations

import warnings
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
import respx

from pinecone import AsyncPinecone, Pinecone, ServerlessSpec
from tests.factories import make_index_response

BASE_URL = "https://api.pinecone.io"
SCHEMA = {"fields": {"embedding": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}}
EMBED = {"model": "multilingual-e5-large", "field_map": {"text": "chunk_text"}}
LEGACY: dict[str, Any] = {
    "mode": "Dedicated",
    "dedicated": {"node_type": "t1", "scaling": "Manual", "manual": {"shards": 2, "replicas": 3}},
}


def _mock_control_plane() -> None:
    index = httpx.Response(200, json=make_index_response(name="idx"))
    respx.post(f"{BASE_URL}/indexes").mock(return_value=index)
    respx.post(f"{BASE_URL}/indexes/create-for-model").mock(return_value=index)
    respx.patch(f"{BASE_URL}/indexes/idx").mock(return_value=index)
    respx.get(f"{BASE_URL}/indexes/idx").mock(return_value=index)
    respx.post(f"{BASE_URL}/backups/bk-1/create-index").mock(
        return_value=httpx.Response(202, json={"restore_job_id": "rj-1", "index_id": "idx-1"})
    )


def _shards_warnings(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning) and "['manual']['shards']" in str(w.message)
    ]


SYNC_CALLS: dict[str, Callable[[Pinecone], object]] = {
    "indexes.create": lambda pc: pc.indexes.create(
        name="idx", schema=SCHEMA, read_capacity=LEGACY, timeout=-1
    ),
    "indexes.create_for_model": lambda pc: pc.indexes.create_for_model(
        name="idx", cloud="aws", region="us-east-1", embed=EMBED, read_capacity=LEGACY, timeout=-1
    ),
    "indexes.configure": lambda pc: pc.indexes.configure("idx", read_capacity=LEGACY),
    "backups.restore": lambda pc: pc.backups.restore(
        name="idx", backup_id="bk-1", read_capacity=LEGACY, timeout=-1
    ),
    "create_index_from_backup": lambda pc: pc.create_index_from_backup(
        name="idx", backup_id="bk-1", read_capacity=LEGACY, timeout=-1
    ),
    "legacy create_index(spec=)": lambda pc: pc.create_index(
        "idx",
        ServerlessSpec(cloud="aws", region="us-east-1", read_capacity=LEGACY),
        4,
        timeout=-1,
    ),
    "legacy configure_index": lambda pc: pc.configure_index("idx", read_capacity=LEGACY),
}

ASYNC_CALLS: dict[str, Callable[[AsyncPinecone], Awaitable[object]]] = {
    "indexes.create": lambda pc: pc.indexes.create(
        name="idx", schema=SCHEMA, read_capacity=LEGACY, timeout=-1
    ),
    "indexes.create_for_model": lambda pc: pc.indexes.create_for_model(
        name="idx", cloud="aws", region="us-east-1", embed=EMBED, read_capacity=LEGACY, timeout=-1
    ),
    "indexes.configure": lambda pc: pc.indexes.configure("idx", read_capacity=LEGACY),
    "backups.restore": lambda pc: pc.backups.restore(
        name="idx", backup_id="bk-1", read_capacity=LEGACY, timeout=-1
    ),
    "create_index_from_backup": lambda pc: pc.create_index_from_backup(
        name="idx", backup_id="bk-1", read_capacity=LEGACY, timeout=-1
    ),
    "legacy create_index(spec=)": lambda pc: pc.create_index(
        "idx",
        ServerlessSpec(cloud="aws", region="us-east-1", read_capacity=LEGACY),
        4,
        timeout=-1,
    ),
    "legacy configure_index": lambda pc: pc.configure_index("idx", read_capacity=LEGACY),
}


@pytest.mark.parametrize("call", list(SYNC_CALLS.values()), ids=list(SYNC_CALLS))
@respx.mock
def test_the_warning_points_at_the_caller(call: Callable[[Pinecone], object]) -> None:
    _mock_control_plane()
    pc = Pinecone(api_key="test-key")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(pc)

    (warning,) = _shards_warnings(caught)
    assert warning.filename == __file__


@pytest.mark.parametrize("call", list(ASYNC_CALLS.values()), ids=list(ASYNC_CALLS))
@respx.mock
async def test_async_the_warning_points_at_the_caller(
    call: Callable[[AsyncPinecone], Awaitable[object]],
) -> None:
    _mock_control_plane()

    async with AsyncPinecone(api_key="test-key") as pc:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await call(pc)

    (warning,) = _shards_warnings(caught)
    assert warning.filename == __file__
