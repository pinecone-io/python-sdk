"""Response decoding reads values this SDK does not know instead of failing (C6)."""

from __future__ import annotations

import enum
from typing import Any

import pytest
from msgspec import Struct

from pinecone._internal.adapters._decode import (
    convert_response,
    decode_response,
    decode_response_lax,
)
from pinecone._internal.adapters._open import drop_unknown_values
from pinecone.errors.exceptions import ResponseParsingError
from tests.unit.json_reference import reference_dumps


class Cat(Struct, tag="cat", tag_field="kind", kw_only=True):
    lives: int


class Dog(Struct, tag="dog", tag_field="kind", kw_only=True):
    good: bool


Pet = Cat | Dog


class Color(str, enum.Enum):
    RED = "red"


class Owner(Struct, kw_only=True):
    name: str
    pet: Pet | None = None
    pets: list[Pet] = []
    by_name: dict[str, Pet] = {}
    color: Color | None = None
    colors: list[Color] = []


class Leash(Struct, kw_only=True):
    pet: Pet
    length: int


class Yard(Struct, kw_only=True):
    leashes: list[Leash]
    count: str


def test_an_unknown_variant_in_an_optional_field_reads_as_none() -> None:
    owner = decode_response(b'{"name": "a", "pet": {"kind": "ferret", "lives": 1}}', Owner)

    assert owner.pet is None
    assert owner.name == "a"


def test_an_unknown_variant_in_a_list_is_skipped_and_the_rest_kept() -> None:
    data = {"name": "a", "pets": [{"kind": "cat", "lives": 9}, {"kind": "ferret"}]}

    owner = convert_response(data, Owner)

    assert owner.pets == [Cat(lives=9)]


def test_an_unknown_variant_in_a_map_is_skipped_and_the_rest_kept() -> None:
    data = {"name": "a", "by_name": {"tom": {"kind": "cat", "lives": 9}, "x": {"kind": "?"}}}

    owner = convert_response(data, Owner)

    assert owner.by_name == {"tom": Cat(lives=9)}


def test_unknown_enum_values_read_as_none_or_are_skipped() -> None:
    owner = convert_response({"name": "a", "color": "mauve", "colors": ["red", "mauve"]}, Owner)

    assert owner.color is None
    assert owner.colors == [Color.RED]


def test_a_required_unknown_value_drops_its_enclosing_list_item() -> None:
    data = {
        "count": "2",
        "leashes": [
            {"pet": {"kind": "dog", "good": True}, "length": 2},
            {"pet": {"kind": "ferret"}, "length": 3},
        ],
    }

    yard = convert_response(data, Yard)

    assert yard.leashes == [Leash(pet=Dog(good=True), length=2)]


def test_lax_decoding_still_coerces_after_dropping_unknown_values() -> None:
    data = reference_dumps(
        {"name": "a", "pet": {"kind": "ferret"}, "pets": [{"kind": "cat", "lives": "3"}]}
    )

    owner = decode_response_lax(data, Owner)

    assert owner.pet is None
    assert owner.pets == [Cat(lives=3)]


def test_unknown_keys_are_ignored_at_every_level() -> None:
    data = {
        "name": "a",
        "extra": {"nested": [1]},
        "pet": {"kind": "dog", "good": False, "extra": 1},
    }

    assert convert_response(data, Owner).pet == Dog(good=False)


def test_the_input_is_not_mutated() -> None:
    data: dict[str, Any] = {"name": "a", "pets": [{"kind": "x"}], "pet": {"kind": "y"}}
    before = reference_dumps(data)

    convert_response(data, Owner)

    assert reference_dumps(data) == before


def test_a_value_missing_its_tag_is_not_treated_as_unknown() -> None:
    data = {"name": "a", "pets": [{"lives": 1}]}

    assert drop_unknown_values(data, Owner) == (data, False)
    with pytest.raises(ResponseParsingError):
        convert_response(data, Owner)


def test_a_malformed_known_value_still_fails() -> None:
    with pytest.raises(ResponseParsingError, match="Owner"):
        decode_response(b'{"name": "a", "pet": {"kind": "cat", "lives": "nine"}}', Owner)


def test_an_unknown_top_level_variant_fails_with_the_union_named() -> None:
    with pytest.raises(ResponseParsingError, match="Cat"):
        convert_response({"kind": "ferret"}, Pet)


def test_invalid_json_still_fails() -> None:
    with pytest.raises(ResponseParsingError):
        decode_response(b"not json", Owner)
