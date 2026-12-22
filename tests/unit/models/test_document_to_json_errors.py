"""``to_json`` on a document type raises a PineconeTypeError that names the field."""

from __future__ import annotations

import json
import math
from enum import Enum
from typing import Any, NamedTuple

import pytest

from pinecone import Document, DocumentRecord, PineconeError, UpdateDocumentRecord
from pinecone.errors.exceptions import PineconeTypeError

TYPES = [Document, DocumentRecord, UpdateDocumentRecord]


class _Float(float):
    pass


class _Point(NamedTuple):
    x: int
    y: int


class _Level(int, Enum):
    HIGH = 1

    def __new__(cls, number: int) -> _Level:
        member = int.__new__(cls, number)
        member._value_ = object()
        return member


def _nested(depth: int, value: Any = 1) -> Any:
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
        ({"x": _nested(255, object())}, None),
    ],
    ids=["object", "nested-set", "integer", "key", "surrogate", "depth", "depth-hides-value"],
)
def test_a_value_json_cannot_hold_names_its_field(
    cls: type, fields: dict[str, Any], path: str | None
) -> None:
    with pytest.raises(PineconeError) as excinfo:
        cls({"_id": "a", **fields}).to_json()
    assert isinstance(excinfo.value, PineconeTypeError)
    assert isinstance(excinfo.value, TypeError)
    assert excinfo.value.path == path
    too_deep = "it nests dicts and lists more than 254 levels deep. Flatten the structure"
    assert (too_deep in str(excinfo.value)) is (path is None)


@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize(
    ("value", "type_name"),
    [(_Float(0.5), "_Float"), (_Point(1, 2), "_Point"), (_Level.HIGH, "object")],
    ids=["float-subclass", "namedtuple", "enum-value"],
)
def test_a_refused_subclass_names_its_field_and_type(cls: type, value: Any, type_name: str) -> None:
    with pytest.raises(PineconeTypeError) as excinfo:
        cls({"_id": "a", "ok": [0.5, (1, 2)], "x": {"y": [value]}}).to_json()
    assert excinfo.value.path == "x.y[0]"
    assert f"value of type {type_name} " in str(excinfo.value)


@pytest.mark.parametrize("cls", TYPES)
def test_a_number_that_is_not_finite_becomes_null(cls: type) -> None:
    text = cls({"_id": "a", "x": math.nan, "y": math.inf}).to_json()
    assert json.loads(text) == {"_id": "a", "x": None, "y": None}
