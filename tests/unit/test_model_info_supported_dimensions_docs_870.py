"""``ModelInfo.supported_dimensions`` documents its two shapes (#870).

A model with a fixed set of output dimensions lists them. A model that accepts
any dimension in a range (text-embedding-3-*, gemini-embedding-2) sends no
``supported_dimensions`` key, so the field is ``None`` and the range lives on
the ``"dimension"`` entry of ``supported_parameters``.
"""

from __future__ import annotations

import doctest
from typing import Any

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import DEFAULT_BASE_URL
from pinecone.async_client.inference import AsyncInference
from pinecone.client.inference import Inference
from pinecone.models.inference.models import ModelInfo

BASE_URL = "https://api.test.pinecone.io"

RANGE_MODEL: dict[str, Any] = {
    "model": "text-embedding-3-small",
    "short_description": "OpenAI embedding model",
    "type": "embed",
    "supported_parameters": [
        {
            "parameter": "dimension",
            "type": "numeric_range",
            "value_type": "integer",
            "required": False,
            "min": 1,
            "max": 1536,
            "default": 1536,
        },
    ],
    "vector_type": "dense",
    "default_dimension": 1536,
}

FIXED_MODEL: dict[str, Any] = {
    "model": "multilingual-e5-large",
    "short_description": "Multilingual embedding model",
    "type": "embed",
    "supported_parameters": [],
    "vector_type": "dense",
    "default_dimension": 1024,
    "supported_dimensions": [1024],
    "modalities": ["text"],
}


@respx.mock
def test_model_info_docstring_examples_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PINECONE_CONTROLLER_HOST", raising=False)
    respx.get(f"{DEFAULT_BASE_URL}/models/multilingual-e5-large").mock(
        return_value=httpx.Response(200, json=FIXED_MODEL),
    )
    respx.get(f"{DEFAULT_BASE_URL}/models/text-embedding-3-small").mock(
        return_value=httpx.Response(200, json=RANGE_MODEL),
    )
    runner = doctest.DocTestRunner()
    for test in doctest.DocTestFinder(recurse=False).find(ModelInfo):
        runner.run(test)
    results = runner.summarize(verbose=False)
    assert results.attempted > 0
    assert results.failed == 0


def _mock_range_model() -> None:
    respx.get(f"{BASE_URL}/models/text-embedding-3-small").mock(
        return_value=httpx.Response(200, json=RANGE_MODEL),
    )


def _assert_range_shape(info: ModelInfo) -> None:
    assert info.supported_dimensions is None
    dim = next(p for p in info.supported_parameters if p.parameter == "dimension")
    assert (dim.type, dim.min, dim.max) == ("numeric_range", 1, 1536)


@respx.mock
def test_sync_get_model_range_model_has_no_dimension_list() -> None:
    _mock_range_model()
    inference = Inference(config=PineconeConfig(api_key="test-key", host=BASE_URL))
    _assert_range_shape(inference.get_model(model="text-embedding-3-small"))


@respx.mock
@pytest.mark.asyncio
async def test_async_get_model_range_model_has_no_dimension_list() -> None:
    _mock_range_model()
    inference = AsyncInference(config=PineconeConfig(api_key="test-key", host=BASE_URL))
    _assert_range_shape(await inference.get_model(model="text-embedding-3-small"))
