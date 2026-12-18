"""A malformed dict ``score_by`` clause is sent as given; the server's 400 names the problem."""

from __future__ import annotations

from typing import Any

import pytest

from pinecone._internal import documents_helpers as h


def _search(*clauses: dict[str, Any]) -> dict[str, Any]:
    return h._build_search_documents_body(
        score_by=list(clauses), top_k=1, include_fields=None, filter=None
    )


@pytest.mark.parametrize(
    "clause",
    [
        {"type": "embed", "field": "body", "query": "x", "params": {}},
        {"type": "text", "query": "x"},
        {"type": "query_string", "query": "x", "boost": 2},
        {"query": "x"},
        {"type": "bogus", "query": "x"},
    ],
    ids=["unknown-key", "missing-fields", "rejected-key", "missing-type", "unknown-type"],
)
def test_malformed_dict_clause_reaches_the_body_unchanged(clause: dict[str, Any]) -> None:
    assert _search(clause)["score_by"] == [clause]


def test_every_dict_clause_keeps_its_position() -> None:
    first = {"type": "text", "query": "x", "fields": ["a"]}
    second = {"type": "text", "query": "x"}
    assert _search(first, second)["score_by"] == [first, second]
