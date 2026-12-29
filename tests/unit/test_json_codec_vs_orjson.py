"""The JSON codec against ``orjson.dumps``, the encoder 8.x used through 8.1.2.

orjson is a development dependency only, kept here as an independent reference. The
generated bodies hold what a request body can hold once the client has sanitized it:
JSON types, with any key or number a caller may have put in them.

The two may differ in three ways, and each is checked rather than skipped:

* a float may be spelled differently, with the same value;
* dict keys that are not ``str`` are written as strings where orjson refuses them;
* integers wider than 64 bits are written out where orjson refuses them.
"""

from __future__ import annotations

import json
import math
from typing import Any

import orjson
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pinecone._json_codec import dumps, loads

_DIFFERENTIAL = settings(derandomize=True, max_examples=500, deadline=None, database=None)

_TEXT = st.text(alphabet=st.characters(exclude_categories=["Cs"]), max_size=12)
_INT64 = st.integers(min_value=-(2**63), max_value=2**64 - 1)
_FINITE = st.floats(allow_nan=False, allow_infinity=False)


def _bodies(leaves: st.SearchStrategy[Any], keys: st.SearchStrategy[Any]) -> Any:
    return st.recursive(
        leaves,
        lambda children: st.one_of(
            st.lists(children, max_size=5),
            st.lists(children, max_size=3).map(tuple),
            st.dictionaries(keys, children, max_size=5),
        ),
        max_leaves=25,
    )


_PLAIN_LEAVES = st.one_of(st.none(), st.booleans(), _TEXT, _INT64, _FINITE)
_PLAIN = _bodies(_PLAIN_LEAVES, _TEXT)
_ANY = _bodies(
    st.one_of(
        _PLAIN_LEAVES,
        st.sampled_from([math.nan, math.inf, -math.inf]),
        st.sampled_from([2**64, -(2**63) - 1, 2**90]),
    ),
    st.one_of(_TEXT, _INT64, _FINITE, st.booleans(), st.none()),
)


def _same(ours: Any, theirs: Any) -> bool:
    """Return whether two parsed values are equal, telling 1, 1.0, True and -0.0 apart."""
    if type(ours) is not type(theirs):
        return False
    if isinstance(ours, dict):
        return list(ours) == list(theirs) and all(_same(ours[key], theirs[key]) for key in ours)
    if isinstance(ours, list):
        return len(ours) == len(theirs) and all(map(_same, ours, theirs))
    if isinstance(ours, float):
        return ours == theirs and math.copysign(1, ours) == math.copysign(1, theirs)
    return bool(ours == theirs)


def _key_text(key: Any) -> str:
    if isinstance(key, str):
        return key
    return "null" if key is None else str(key).lower() if isinstance(key, bool) else repr(key)


def _is_wide(value: Any) -> bool:
    return type(value) is int and not -(2**63) <= value < 2**64


def _orjson_refuses(value: Any) -> bool:
    if isinstance(value, dict):
        return any(type(key) is not str or _orjson_refuses(value[key]) for key in value)
    if isinstance(value, (list, tuple)):
        return any(map(_orjson_refuses, value))
    return _is_wide(value)


def _as_orjson_accepts(value: Any) -> Any:
    """Return *value* with its keys as strings and each wide integer as a tagged string."""
    if isinstance(value, dict):
        return {_key_text(key): _as_orjson_accepts(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_orjson_accepts(item) for item in value]
    return f"wide:{value}" if _is_wide(value) else value


def _allow_differences(value: Any) -> Any:
    """Return our parsed output with each wide integer as the tagged string."""
    if isinstance(value, dict):
        return {key: _allow_differences(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_allow_differences(item) for item in value]
    return f"wide:{value}" if _is_wide(value) else value


@_DIFFERENTIAL
@given(_PLAIN)
def test_plain_bodies_have_the_value_orjson_writes(body: Any) -> None:
    assert _same(json.loads(dumps(body)), json.loads(orjson.dumps(body)))


@_DIFFERENTIAL
@given(_ANY)
def test_any_body_differs_from_orjson_only_as_allowed(body: Any) -> None:
    if _orjson_refuses(body):
        with pytest.raises(TypeError):
            orjson.dumps(body)
    ours = _allow_differences(json.loads(dumps(body)))
    assert _same(ours, json.loads(orjson.dumps(_as_orjson_accepts(body))))


@_DIFFERENTIAL
@given(_PLAIN)
def test_decoding_reads_what_orjson_reads(body: Any) -> None:
    encoded = orjson.dumps(body)
    assert _same(loads(encoded), orjson.loads(encoded))
