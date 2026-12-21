"""The document write and list responses convert to a dict like every other response."""

from __future__ import annotations

from typing import Any

import pytest

from pinecone.models._mixin import StructDictMixin
from pinecone.models.documents.responses import (
    DeleteDocumentsResponse,
    DocumentUpdateUsage,
    DocumentUpsertUsage,
    ListedDocumentRecord,
    UpdateDocumentsResponse,
    UpsertDocumentsResponse,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            UpsertDocumentsResponse(
                upserted_count=2, usage=DocumentUpsertUsage(embed_total_tokens=7)
            ),
            {"upserted_count": 2, "usage": {"embed_total_tokens": 7}, "response_info": None},
        ),
        (
            DeleteDocumentsResponse(matched_records=3),
            {"matched_records": 3, "response_info": None},
        ),
        (
            UpdateDocumentsResponse(
                matched_records=1, usage=DocumentUpdateUsage(embed_total_tokens=4)
            ),
            {"matched_records": 1, "usage": {"embed_total_tokens": 4}, "response_info": None},
        ),
        (ListedDocumentRecord(id="article-101"), {"id": "article-101"}),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, StructDictMixin) else "",
)
def test_to_dict_and_item_access(response: StructDictMixin, expected: dict[str, Any]) -> None:
    assert response.to_dict() == expected
    assert list(response.keys()) == list(expected)
    first = next(iter(expected))
    assert response[first] == expected[first]
