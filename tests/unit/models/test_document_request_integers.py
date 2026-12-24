"""A document request model rejects a non-integer with a PineconeError."""

from __future__ import annotations

from typing import Any

import pytest

from pinecone import DenseVectorQuery, PineconeError
from pinecone.models.documents.requests import FetchDocumentsRequest, SearchDocumentsRequest

SCORE_BY = [DenseVectorQuery(field="your_vector", values=[0.1])]


@pytest.mark.parametrize(
    ("model", "kwargs"),
    [
        (SearchDocumentsRequest, {"score_by": SCORE_BY, "top_k": "5"}),
        (FetchDocumentsRequest, {"filter": {"year": 2024}, "limit": "5"}),
    ],
)
def test_a_non_integer_raises_a_pinecone_type_error(model: Any, kwargs: dict[str, Any]) -> None:
    with pytest.raises(PineconeError, match="must be an integer") as excinfo:
        model(**kwargs)
    assert isinstance(excinfo.value, TypeError)
