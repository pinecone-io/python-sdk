"""``to_json`` on a document type raises a PineconeTypeError that names the field."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from pinecone import Document, DocumentRecord, PineconeError, UpdateDocumentRecord
from pinecone.errors.exceptions import PineconeTypeError

TYPES = [Document, DocumentRecord, UpdateDocumentRecord]


def _nested(depth: int) -> Any:
    value: Any = 1
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize(
    ("fields", "path"),
    [
        ({"x": object()}, "x"),
        ({"x": {"tags": ["a", {"b"}]}}, "x.tags[1]"),
        ({"x": 2**64}, "x"),
        ({"x": {1: "a"}}, "x"),
        ({"x": "\ud800"}, "x"),
        ({"x": _nested(300)}, None),
    ],
    ids=["object", "nested-set", "integer", "key", "surrogate", "depth"],
)
def test_a_value_json_cannot_hold_names_its_field(
    cls: type, fields: dict[str, Any], path: str | None
) -> None:
    with pytest.raises(PineconeError) as excinfo:
        cls({"_id": "a", **fields}).to_json()
    assert isinstance(excinfo.value, PineconeTypeError)
    assert isinstance(excinfo.value, TypeError)
    assert excinfo.value.path == path


@pytest.mark.parametrize("cls", TYPES)
def test_a_number_that_is_not_finite_becomes_null(cls: type) -> None:
    text = cls({"_id": "a", "x": math.nan, "y": math.inf}).to_json()
    assert json.loads(text) == {"_id": "a", "x": None, "y": None}
