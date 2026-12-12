"""A dict ``score_by`` clause that fails names its position, type and accepted keys (#860)."""

from __future__ import annotations

from typing import Any

import pytest

from pinecone import PineconeValueError
from pinecone._internal import documents_helpers as h


def _search(*clauses: dict[str, Any]) -> None:
    h._build_search_documents_body(
        score_by=list(clauses), top_k=1, include_fields=None, filter=None
    )


def test_unknown_key_names_position_type_and_accepted_keys() -> None:
    with pytest.raises(PineconeValueError) as excinfo:
        _search({"type": "embed", "field": "body", "query": "x", "params": {}})
    assert str(excinfo.value) == (
        "'score_by[0]' (type 'embed'): Object contains unknown field `params`. "
        "Clauses of type 'embed' accept the keys: type, query, field, fields, parameters."
    )


def test_position_is_the_failing_clause() -> None:
    with pytest.raises(PineconeValueError, match=r"^'score_by\[1\]' \(type 'text'\)"):
        _search(
            {"type": "text", "query": "x", "fields": ["a"]},
            {"type": "text", "query": "x"},
        )


def test_query_string_does_not_advertise_the_keys_it_rejects() -> None:
    with pytest.raises(PineconeValueError) as excinfo:
        _search({"type": "query_string", "query": "x", "boost": 2})
    assert str(excinfo.value).endswith("accept the keys: type, query.")


@pytest.mark.parametrize("clause", [{"query": "x"}, {"type": "", "query": "x"}])
def test_missing_or_blank_type_lists_the_types(clause: dict[str, Any]) -> None:
    with pytest.raises(PineconeValueError, match=r"^'score_by\[0\]': ") as excinfo:
        _search(clause)
    assert "needs a non-blank 'type', such as 'text', 'query_string', 'dense_vector'" in str(
        excinfo.value
    )
