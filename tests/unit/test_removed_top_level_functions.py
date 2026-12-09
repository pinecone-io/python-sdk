from __future__ import annotations

import json
import warnings

import httpx
import pytest
import respx

import pinecone

REMOVED_NAMES = [
    "init",
    "create_index",
    "delete_index",
    "list_indexes",
    "describe_index",
    "configure_index",
    "scale_index",
    "create_collection",
    "delete_collection",
    "describe_collection",
    "list_collections",
]


@pytest.mark.parametrize("name", REMOVED_NAMES)
def test_removed_function_raises_attribute_error(name: str) -> None:
    with pytest.raises(AttributeError) as exc_info:
        getattr(pinecone, name)
    msg = str(exc_info.value)
    assert name in msg
    assert "no longer a top-level attribute of the pinecone package" in msg
    assert "Example:" in msg


def test_removed_function_calls_raise_attribute_error() -> None:
    with pytest.raises(AttributeError):
        pinecone.init()  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["configure_index", "scale_index"])
def test_replica_example_runs_without_a_deprecation_warning(name: str) -> None:
    with pytest.raises(AttributeError) as exc_info:
        getattr(pinecone, name)
    example = str(exc_info.value).split("Example:", 1)[1]
    assert "replicas=" not in example
    assert "pc.indexes.configure('my_index', deployment={'replicas': 2})" in example

    with respx.mock(base_url="https://api.pinecone.io") as router:
        route = router.patch("/indexes/my_index").mock(return_value=httpx.Response(202, json={}))
        pc = pinecone.Pinecone(api_key="YOUR_API_KEY")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            try:
                pc.indexes.configure("my_index", deployment={"replicas": 2})
            except pinecone.PineconeError:
                pass
        assert json.loads(route.calls.last.request.content) == {"deployment": {"replicas": 2}}
