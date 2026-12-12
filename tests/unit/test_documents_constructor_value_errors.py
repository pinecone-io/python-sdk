"""Score-by clause and document record constructors raise ``PineconeValueError`` (#860)."""

from __future__ import annotations

from typing import Any

import pytest

from pinecone import PineconeError, PineconeValueError
from pinecone.models.documents.document import DocumentRecord, UpdateDocumentRecord
from pinecone.models.documents.score_by import (
    DenseVectorQuery,
    EmbedQuery,
    QueryStringQuery,
    SparseEmbedQuery,
    SparseVectorQuery,
    TextQuery,
)
from pinecone.models.vectors.sparse import SparseValues

_BAD_CONSTRUCTIONS: list[tuple[Any, dict[str, Any]]] = [
    (TextQuery, {"query": "roman"}),
    (TextQuery, {"query": "roman", "fields": ["a"], "field": "b"}),
    (QueryStringQuery, {"query": "roman", "fields": ["title"]}),
    (DenseVectorQuery, {"values": [0.1]}),
    (DenseVectorQuery, {"field": "v", "values": []}),
    (DenseVectorQuery, {"fields": ["a", "b"], "values": [0.1]}),
    (SparseVectorQuery, {"sparse_values": SparseValues(indices=[1], values=[0.5])}),
    (EmbedQuery, {"field": "body", "query": ""}),
    (EmbedQuery, {"query": "rome"}),
    (SparseEmbedQuery, {"field": "body", "query": ""}),
    (SparseEmbedQuery, {"query": "rome"}),
    (DocumentRecord, {"title": "no id"}),
    (DocumentRecord, {"_id": ""}),
    (UpdateDocumentRecord, {"_id": "a", "_remove_fields": "title"}),
    (UpdateDocumentRecord, {"_id": "a", "title": "x", "_remove_fields": ["title"]}),
]


@pytest.mark.parametrize(("cls", "kwargs"), _BAD_CONSTRUCTIONS)
def test_constructor_mistakes_are_pinecone_value_errors(cls: Any, kwargs: dict[str, Any]) -> None:
    with pytest.raises(PineconeError) as excinfo:
        cls(**kwargs)
    assert isinstance(excinfo.value, PineconeValueError)
    assert isinstance(excinfo.value, ValueError)
