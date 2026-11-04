"""Unit tests for the Document dict-wrapper model (2026-07)."""

from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pinecone.models.documents.document import Document


def test_typed_id() -> None:
    doc = Document({"_id": "doc-1", "_score": 0.9})
    assert doc.id == "doc-1"
    assert doc._id == "doc-1"


def test_typed_score() -> None:
    doc = Document({"_id": "doc-1", "_score": 0.75})
    assert doc.score == 0.75
    assert doc._score == 0.75


def test_typed_score_none_when_absent() -> None:
    doc = Document({"_id": "doc-1"})
    assert doc.score is None
    assert doc._score is None


def test_typed_score_coercion() -> None:
    doc = Document({"_id": "doc-1", "_score": 1})
    assert isinstance(doc.score, float)
    assert doc.score == 1.0
    assert doc._score == 1.0


def test_dynamic_attribute_access() -> None:
    doc = Document({"_id": "doc-1", "title": "Ancient Rome"})
    assert doc.title == "Ancient Rome"


def test_dynamic_attribute_missing_raises() -> None:
    doc = Document({"_id": "doc-1"})
    with pytest.raises(AttributeError):
        _ = doc.nonexistent


def test_get_existing_key() -> None:
    doc = Document({"_id": "doc-1", "category": "history"})
    assert doc.get("category") == "history"


def test_get_missing_key_returns_none() -> None:
    doc = Document({"_id": "doc-1"})
    assert doc.get("missing") is None


def test_get_missing_key_with_default() -> None:
    doc = Document({"_id": "doc-1"})
    assert doc.get("missing", "fallback") == "fallback"


def test_to_dict_returns_shallow_copy() -> None:
    data = {"_id": "doc-1", "_score": 0.5, "title": "Test"}
    doc = Document(data)
    result = doc.to_dict()
    assert result == data
    result["title"] = "Modified"
    assert doc.get("title") == "Test"


def test_to_json_roundtrip() -> None:
    data = {"_id": "doc-1", "_score": 0.5, "title": "Test"}
    doc = Document(data)
    parsed = json.loads(doc.to_json())
    assert parsed == data


def test_unknown_fields_survive_decode_to_dict_round_trip() -> None:
    data = {
        "_id": "doc-1",
        "_score": 0.5,
        "custom_nested": {"a": [1, 2, {"b": "c"}]},
        "unknown_future_field": "kept",
        "": "empty-key",
    }
    assert Document(data).to_dict() == data


def test_score_collision_typed_property_wins() -> None:
    doc = Document({"_id": "doc-1", "_score": 99.9})
    assert doc.score == 99.9
    assert doc.get("_score") == 99.9


def test_id_collision_typed_property_wins() -> None:
    doc = Document({"_id": "primary", "id": "secondary"})
    assert doc.id == "primary"
    assert doc._id == "primary"
    assert doc.get("_id") == "primary"
    assert doc.get("id") == "secondary"


def test_id_property_does_not_fall_back_to_user_field() -> None:
    doc = Document({"id": "user-field"})
    with pytest.raises(AttributeError):
        _ = doc.id
    with pytest.raises(AttributeError):
        _ = doc._id
    assert doc.get("id") == "user-field"
    assert doc.to_dict() == {"id": "user-field"}


def test_repr_no_extra_fields() -> None:
    doc = Document({"_id": "doc-1", "_score": 0.5})
    assert repr(doc) == "Document(id='doc-1', score=0.5, fields=[])"


def test_repr_names_fields_not_values() -> None:
    doc = Document({"_id": "doc-1", "_score": 0.5, "title": "Rome", "year": 2024})
    assert repr(doc) == "Document(id='doc-1', score=0.5, fields=['title', 'year'])"
    assert "Rome" not in repr(doc)


_CLAIM = "The Eiffel Tower is 330 metres tall."


@pytest.fixture
def claim_doc() -> Document:
    return Document({"_id": "c0", "_score": 0.8675, "claim": _CLAIM})


def test_repr_matches_issue_858(claim_doc: Document) -> None:
    assert repr(claim_doc) == "Document(id='c0', score=0.8675, fields=['claim'])"


def test_getitem_reads_a_field(claim_doc: Document) -> None:
    assert claim_doc["claim"] == _CLAIM


def test_getitem_reads_reserved_keys_by_json_name(claim_doc: Document) -> None:
    assert claim_doc["_id"] == "c0"
    assert claim_doc["_score"] == 0.8675


def test_getitem_missing_raises_key_error_naming_present_fields(claim_doc: Document) -> None:
    with pytest.raises(KeyError) as exc_info:
        _ = claim_doc["nope"]
    message = str(exc_info.value)
    assert "'nope'" in message
    assert "['claim']" in message
    assert "include_fields" in message


def test_contains(claim_doc: Document) -> None:
    assert "claim" in claim_doc
    assert "nope" not in claim_doc


def test_dir_lists_fields(claim_doc: Document) -> None:
    names = dir(claim_doc)
    assert "claim" in names
    assert "id" in names
    assert "get" in names


def test_iteration_is_a_type_error_not_a_key_error(claim_doc: Document) -> None:
    with pytest.raises(TypeError, match="not iterable"):
        iter(claim_doc)  # type: ignore[call-overload]


def test_missing_attribute_message_points_to_working_reads(claim_doc: Document) -> None:
    with pytest.raises(AttributeError) as exc_info:
        _ = claim_doc.fields
    message = str(exc_info.value)
    assert "'fields'" in message
    assert "['claim']" in message
    assert "doc.claim" in message
    assert "doc.get('claim')" in message
    assert "include_fields" in message


def test_search_match_without_fields_says_what_to_pass_to_search() -> None:
    doc = Document({"_id": "c0", "_score": 0.8675})
    expected = (
        "'Document' has no field 'claim': this search match carries only its ID and score. "
        "Pass include_fields=['claim'] (or ['*']) to search() to return it"
    )
    with pytest.raises(AttributeError) as attr_info:
        _ = doc.claim
    assert str(attr_info.value) == expected
    with pytest.raises(KeyError) as key_info:
        _ = doc["claim"]
    assert key_info.value.args[0] == expected


def test_fetched_document_without_fields_does_not_blame_the_search() -> None:
    with pytest.raises(AttributeError) as exc_info:
        _ = Document({"_id": "c1"}).claim
    message = str(exc_info.value)
    assert message == (
        "'Document' has no field 'claim': this document carries only its ID. "
        "It does not store 'claim', or the fetch's include_fields left it out"
    )
    assert "search()" not in message


def test_search_match_with_other_fields_points_at_include_fields() -> None:
    doc = Document({"_id": "c0", "_score": 0.8675, "claim": "x", "source": "y"})
    with pytest.raises(AttributeError) as exc_info:
        _ = doc.year
    assert str(exc_info.value) == (
        "'Document' has no field 'year'. This document has: ['claim', 'source']; "
        "read one as doc.claim or doc.get('claim'). A search returns only the fields "
        "named in include_fields: add 'year' there if the document stores it"
    )


def test_fetched_document_with_other_fields_uses_the_fetch_wording() -> None:
    doc = Document({"_id": "c1", "title": "t"})
    with pytest.raises(KeyError) as exc_info:
        _ = doc["claim2"]
    message = exc_info.value.args[0]
    assert message.endswith(
        "This document does not store 'claim2', or the fetch's include_fields left it out"
    )
    assert "A search returns" not in message


@pytest.mark.parametrize(
    "doc",
    [
        Document({"_id": "c0", "_score": 0.5}),
        Document({"_id": "c1"}),
        Document({"_id": "c0", "_score": 0.5, "claim": "x"}),
        Document({"_id": "c1", "claim": "x"}),
    ],
)
def test_attribute_error_messages_have_no_trailing_period(doc: Document) -> None:
    with pytest.raises(AttributeError) as exc_info:
        _ = doc.unrelated_name
    assert not str(exc_info.value).endswith(".")


def test_close_match_attribute_error_drops_the_include_fields_hint(
    claim_doc: Document,
) -> None:
    with pytest.raises(AttributeError) as exc_info:
        _ = claim_doc.Claim
    message = str(exc_info.value)
    assert message == (
        "'Document' has no field 'Claim'. This document has: ['claim']; "
        "read one as doc.claim or doc.get('claim')"
    )
    assert "Did you mean" not in message


def test_close_match_key_error_suggests_the_field(claim_doc: Document) -> None:
    with pytest.raises(KeyError) as exc_info:
        _ = claim_doc["Claim"]
    message = exc_info.value.args[0]
    assert message.endswith("Did you mean 'claim'?")
    assert "include_fields" not in message


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("id", "'Document' has no field 'id'; the document ID is not a field. Read it as doc.id"),
        (
            "score",
            "'Document' has no field 'score'; the match score is not a field. Read it as doc.score",
        ),
    ],
)
def test_reserved_names_by_key_point_to_the_property(
    claim_doc: Document, key: str, expected: str
) -> None:
    with pytest.raises(KeyError) as exc_info:
        _ = claim_doc[key]
    assert exc_info.value.args[0] == expected


def test_user_fields_named_id_and_score_stay_readable_by_key() -> None:
    doc = Document({"_id": "c0", "_score": 0.5, "id": "user-id", "score": 7})
    assert doc["id"] == "user-id"
    assert doc["score"] == 7
    assert doc.id == "c0"
    assert doc.score == 0.5


def test_missing_attribute_message_skips_fields_unreachable_as_attributes() -> None:
    doc = Document({"_id": "doc-1", "my-field": 1, "get": 2})
    with pytest.raises(AttributeError) as exc_info:
        _ = doc.title
    message = str(exc_info.value)
    assert "doc.get('my-field')" in message
    assert "doc.my-field" not in message
    assert "doc.get or" not in message


def test_missing_dunder_keeps_the_plain_attribute_error() -> None:
    doc = Document({"_id": "doc-1", "title": "Rome"})
    with pytest.raises(AttributeError) as exc_info:
        _ = doc.__array__
    assert "include_fields" not in str(exc_info.value)


def test_equality_compares_underlying_data() -> None:
    assert Document({"_id": "a", "x": 1}) == Document({"_id": "a", "x": 1})
    assert Document({"_id": "a"}) != Document({"_id": "b"})


_reserved_keys = st.sampled_from(["_id", "_score", "id", "score"])
_field_keys = st.one_of(st.text(max_size=15), _reserved_keys)
_field_values = st.one_of(
    st.text(max_size=15),
    st.integers(min_value=-(2**31), max_value=2**31),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.booleans(),
    st.lists(st.text(max_size=5), max_size=4),
)
_field_dicts = st.dictionaries(_field_keys, _field_values, max_size=8)


@given(data=_field_dicts)
def test_property_get_to_dict_and_attribute_access_agree(data: dict[str, object]) -> None:
    """``get``, ``to_dict``, and attribute access agree for arbitrary field
    dicts, including the reserved names _id/_score/id/score."""
    doc = Document(data)
    assert doc.to_dict() == data
    for key, value in data.items():
        assert doc.get(key) == value
        assert doc[key] == value
        assert key in doc
        assert doc.to_dict()[key] == value
        if key.isidentifier() and not hasattr(Document, key):
            assert getattr(doc, key) == value

    if isinstance(data.get("_id"), str) and data["_id"]:
        assert doc.id == data["_id"]
        assert doc._id == data["_id"]
    raw_score = data.get("_score")
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        assert doc.score == float(raw_score)
        assert doc._score == float(raw_score)


def _shadowing_names() -> set[str]:
    return {
        name
        for name in vars(Document)
        if not (name.startswith("__") and name.endswith("__")) and name != "_data"
    }


def _shadowing_paragraph() -> str:
    doc = Document.__doc__ or ""
    start = doc.index("always win over a document field")
    paragraph_start = doc.rfind("\n\n", 0, start) + 2
    paragraph_end = doc.index("\n\n", start)
    return doc[paragraph_start:paragraph_end]


def test_shadowing_names_cover_the_known_attributes() -> None:
    expected = {"id", "_id", "score", "_score", "get", "to_dict", "to_json"}
    assert _shadowing_names() == expected, (
        "Document gained or lost a public attribute: update the shadowing paragraph in the "
        "Document docstring and this set together"
    )


@pytest.mark.parametrize("name", sorted(_shadowing_names()))
def test_docstring_names_every_attribute_that_shadows_a_field(name: str) -> None:
    assert f"``{name}``" in _shadowing_paragraph()


def test_docstring_says_how_to_read_a_shadowed_field() -> None:
    paragraph = _shadowing_paragraph()
    assert 'doc.get("name")' in paragraph
    assert 'doc.to_dict()["name"]' in paragraph


@pytest.mark.parametrize("name", ["get", "to_dict", "to_json"])
def test_method_wins_over_a_same_named_field_but_get_reads_it(name: str) -> None:
    doc = Document({"_id": "1", name: "field-value"})
    assert callable(getattr(doc, name))
    assert doc[name] == "field-value"
    assert doc.get(name) == "field-value"
    assert doc.to_dict()[name] == "field-value"
