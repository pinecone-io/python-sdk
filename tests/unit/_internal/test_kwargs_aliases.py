from __future__ import annotations

import pytest

from pinecone._internal.kwargs_aliases import (
    legacy_pool_threads,
    namespace_name,
    reject_unknown_kwargs,
    remap_legacy_kwargs,
)
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError


def test_remap_translates_legacy_to_canonical() -> None:
    out = remap_legacy_kwargs(
        {"assistant_name": "foo"},
        aliases={"assistant_name": "name"},
        method_name="create",
    )
    assert out == {"name": "foo"}


def test_remap_preserves_canonical_when_only_canonical_passed() -> None:
    out = remap_legacy_kwargs(
        {"name": "foo"},
        aliases={"assistant_name": "name"},
        method_name="create",
    )
    assert out == {"name": "foo"}


def test_remap_raises_when_both_legacy_and_canonical_passed() -> None:
    with pytest.raises(PineconeValueError) as exc:
        remap_legacy_kwargs(
            {"assistant_name": "foo", "name": "bar"},
            aliases={"assistant_name": "name"},
            method_name="create",
        )
    assert "both" in str(exc.value)
    assert "assistant_name" in str(exc.value)
    assert "name" in str(exc.value)


def test_reject_unknown_raises_on_extra_keys() -> None:
    with pytest.raises(PineconeValueError) as exc:
        reject_unknown_kwargs(
            {"name": "foo", "bogus": 1},
            allowed={"name", "instructions"},
            method_name="create",
        )
    assert "bogus" in str(exc.value)


def test_reject_unknown_passes_when_all_allowed() -> None:
    # No exception
    reject_unknown_kwargs(
        {"name": "foo"},
        allowed={"name", "instructions"},
        method_name="create",
    )


@pytest.mark.parametrize(
    ("name", "kwargs", "expected"),
    [
        ("movies", {}, "movies"),
        (None, {"namespace": "movies"}, "movies"),
        ("", {}, ""),
        (None, {}, ""),
    ],
)
def test_namespace_name_accepts_either_keyword(
    name: str | None, kwargs: dict[str, str], expected: str
) -> None:
    assert namespace_name(name, kwargs, method_name="describe_namespace") == expected


def test_namespace_name_refuses_both_keywords() -> None:
    with pytest.raises(PineconeValueError, match="Provide either name= or namespace=, not both"):
        namespace_name("a", {"namespace": "b"}, method_name="describe_namespace")


def test_namespace_name_refuses_another_keyword() -> None:
    with pytest.raises(
        PineconeTypeError,
        match=r"^describe_namespace\(\) got unexpected keyword arguments: \['nmae'\]$",
    ):
        namespace_name(None, {"namespace": "b", "nmae": "a"}, method_name="describe_namespace")


def test_legacy_pool_threads() -> None:
    assert legacy_pool_threads({"pool_threads": 4}, method_name="Pinecone.Index") == 4
    assert legacy_pool_threads({}, method_name="Pinecone.Index") is None
    with pytest.raises(PineconeTypeError, match=r"Pinecone\.Index\(\) got unexpected"):
        legacy_pool_threads({"pool_threads": 4, "threads": 4}, method_name="Pinecone.Index")
