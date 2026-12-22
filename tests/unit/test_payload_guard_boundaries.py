"""Limits of the request-body guards: integer range, integer precision and nesting depth."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, ClassVar

import msgspec
import pytest

from pinecone._internal.documents_helpers import _imprecise_integer_paths, _refuse_sets
from pinecone._internal.http_client import _encode_json
from pinecone._internal.json_errors import locate_unencodable
from pinecone.errors.exceptions import PineconeTypeError

MAX_DEPTH = 256
MAX_EXACT_INT = 2**53


class _Struct(msgspec.Struct):
    child: Any


@dataclasses.dataclass
class _Dataclass:
    child: Any


class _AttrsLike:
    __attrs_attrs__: ClassVar[tuple[SimpleNamespace, ...]] = (SimpleNamespace(name="child"),)

    def __init__(self, child: Any) -> None:
        self.child = child


def _in_dict(child: Any) -> Any:
    return {"child": child}


def _in_list(child: Any) -> Any:
    return [child]


def _in_tuple(child: Any) -> Any:
    return (child,)


def _nest(leaf: Any, wrap: Callable[[Any], Any], depth: int) -> Any:
    for _ in range(depth):
        leaf = wrap(leaf)
    return leaf


@pytest.mark.parametrize("value", [-(2**63), 2**64 - 1])
def test_encoder_error_skips_an_integer_at_the_range_limit(value: int) -> None:
    with pytest.raises(PineconeTypeError) as excinfo:
        _encode_json({"at_limit": value, "refused": object()})
    assert excinfo.value.path == "refused"


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64])
def test_encoder_error_names_an_integer_past_the_range_limit(value: int) -> None:
    with pytest.raises(PineconeTypeError) as excinfo:
        _encode_json({"past_limit": value, "refused": object()})
    assert excinfo.value.path == "past_limit"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([MAX_EXACT_INT, -MAX_EXACT_INT], []),
        ([0, MAX_EXACT_INT + 1], ["ids[1]"]),
        ([0, -MAX_EXACT_INT - 1], ["ids[1]"]),
        (MAX_EXACT_INT, []),
        (-MAX_EXACT_INT, []),
        (MAX_EXACT_INT + 1, ["ids"]),
        (-MAX_EXACT_INT - 1, ["ids"]),
    ],
)
def test_imprecise_integers_start_one_past_the_exact_float_limit(
    value: Any, expected: list[str]
) -> None:
    assert _imprecise_integer_paths(value, "ids") == expected


@pytest.mark.parametrize(
    ("wrap", "step"), [(_in_dict, ".child"), (_in_list, "[0]"), (_in_tuple, "[0]")]
)
def test_imprecise_integer_walk_stops_past_max_depth(wrap: Callable[[Any], Any], step: str) -> None:
    leaf = MAX_EXACT_INT + 1
    at_limit = _nest(leaf, wrap, MAX_DEPTH)
    assert _imprecise_integer_paths(at_limit, "doc") == ["doc" + step * MAX_DEPTH]
    assert _imprecise_integer_paths(wrap(at_limit), "doc") == []


@pytest.mark.parametrize(
    ("wrap", "step"),
    [
        (_in_dict, ".child"),
        (_in_list, "[0]"),
        (_in_tuple, "[0]"),
        (_Struct, ".child"),
        (_Dataclass, ".child"),
        (_AttrsLike, ".child"),
    ],
)
def test_set_refusal_stops_past_max_depth(wrap: Callable[[Any], Any], step: str) -> None:
    at_limit = _nest({1}, wrap, MAX_DEPTH)
    with pytest.raises(PineconeTypeError) as excinfo:
        _refuse_sets(at_limit, "doc")
    assert excinfo.value.path == "doc" + step * MAX_DEPTH
    _refuse_sets(wrap(at_limit), "doc")


@pytest.mark.parametrize(
    ("wrap", "step"),
    [(_in_dict, ".child"), (_in_list, "[0]"), (_in_tuple, "[0]"), (_Dataclass, ".child")],
)
def test_unencodable_walk_stops_past_max_depth(wrap: Callable[[Any], Any], step: str) -> None:
    at_limit = _nest(object(), wrap, MAX_DEPTH)
    located = locate_unencodable(at_limit, "doc")
    assert located is not None
    assert located[0] == "doc" + step * MAX_DEPTH
    assert locate_unencodable(wrap(at_limit), "doc") is None
