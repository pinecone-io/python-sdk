"""The msgspec codec against orjson, the encoder the SDK used before 11.1.

orjson is a dev dependency only, kept as an oracle. Generated request bodies go
through ``_encode_json`` twice: once as shipped, once with orjson's ``dumps``
patched in. Both must refuse the body with the same Pinecone error class at the
same path, or both must send it with the same parsed value. Generated JSON text
goes through both decoders: both must refuse it, or both must return the same
value.

Every place the two may differ is named in ``ENCODE_ALLOWLIST`` and
``DECODE_ALLOWLIST`` with its reason. A difference outside those fails.

The examples are derandomized and bounded, so a CI run checks the same inputs
every time and cannot flake.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import decimal
import enum
import json
import math
import sys
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from pinecone._internal.documents_helpers import _build_search_documents_body
from pinecone._internal.http_client import _encode_json
from pinecone._internal.json_codec import loads
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError

orjson = pytest.importorskip("orjson")

_DIFFERENTIAL = settings(
    derandomize=True,
    max_examples=400,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_INT64_MIN = -(2**63)
_UINT64_MAX = 2**64 - 1


def _unsign_exponents(encoded: bytes) -> bytes:
    return encoded.replace(b"e+", b"e")


def _same_bytes(encoded: bytes) -> bytes:
    return encoded


def _carry_offset_minutes(encoded: bytes) -> bytes:
    return encoded.replace(b"23:60", b"24:00")


ENCODE_ALLOWLIST: dict[str, tuple[str, Callable[[bytes], bytes]]] = {
    "exponent-sign": (
        "orjson writes a positive float exponent with its sign (1e+16) and msgspec "
        "without (1e16). Both read back as the same float, so the bytes are compared "
        "with the sign removed and the values compared parsed.",
        _unsign_exponents,
    ),
    "orjson-time-fraction": (
        "orjson 3.13 drops the leading zero from a datetime.time whose microseconds are "
        "10000 to 99999, writing 10 ms as 00:00:00.10000, which reads as 100 ms. msgspec "
        "writes time.isoformat(). The oracle writes a naive time with isoformat() too, "
        "so the bytes must then match exactly.",
        _same_bytes,
    ),
    "str-subclass-key": (
        "orjson refuses a dict key whose type subclasses str, such as a str enum member. "
        "11.0.0 sent assistant metadata and file filters through json.dumps, which writes "
        "such a key as its string, and the SDK does the same for every body. The oracle "
        "rewrites those keys as plain str first, so the bytes must then match exactly.",
        _same_bytes,
    ),
    "orjson-offset-carry": (
        "orjson rounds a UTC offset of 23:59:30 or more to 23:60 without carrying the "
        "minute. The SDK writes 24:00. No timezone in use has such an offset.",
        _carry_offset_minutes,
    ),
}

DECODE_ALLOWLIST: dict[str, str] = {
    "wide-int": (
        "orjson reads an integer outside [-2**63, 2**64 - 1] as a float. msgspec reads "
        "it as the exact int, which is equal to orjson's float once rounded to one."
    ),
    "int-beyond-float": (
        "orjson refuses an integer literal too large for a float. msgspec reads it as "
        "the exact int."
    ),
    "deep-nesting": (
        "orjson refuses a document nested more than 1024 levels deep. msgspec stops at "
        "the interpreter's limit instead: past 1024 on Python 3.12 and later, at "
        "sys.getrecursionlimit() before 3.12. Past it, loads raises JSONDecodeError."
    ),
}


class _Color(enum.Enum):
    RED = "red"
    HIGH = 3
    RATIO = 0.5
    NAN = math.nan


class _Name(str, enum.Enum):
    GENRE = "genre"
    EMPTY = ""


class _Key(str):
    pass


@dataclasses.dataclass
class _Row:
    a: Any
    b: Any
    _hidden: Any = None


_SURROGATE_HEAVY = st.text(
    alphabet=st.sampled_from(["a", "é", "😀", "\u2028", "\x00", '"', "\\", "\ud800", "\udfff"]),
    max_size=6,
)


def _rarely(rare: st.SearchStrategy[Any], usual: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    """Draw from *rare* about one time in 20, so most generated bodies are sent."""
    return st.integers(min_value=0, max_value=19).flatmap(lambda n: rare if n == 0 else usual)


_TEXT = _rarely(_SURROGATE_HEAVY, st.text(max_size=12))

_INTS = st.one_of(
    st.integers(min_value=_INT64_MIN, max_value=_UINT64_MAX),
    st.sampled_from([_INT64_MIN, 2**63 - 1, _UINT64_MAX, 0]),
    _rarely(
        st.sampled_from([_INT64_MIN - 1, _UINT64_MAX + 1, 2**90, -(2**90)]),
        st.integers(min_value=-(2**31), max_value=2**31),
    ),
)

_FLOATS = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from(
        [0.0, -0.0, 5e-324, 1e-7, 1e-5, 1e15, 1e16, 1.7976931348623157e308, math.nan, math.inf]
    ),
)

_OFFSETS = st.timedeltas(
    min_value=-datetime.timedelta(hours=23, minutes=59, seconds=59),
    max_value=datetime.timedelta(hours=23, minutes=59, seconds=59),
).map(datetime.timezone)

_DATETIMES = st.datetimes(
    timezones=st.one_of(st.none(), st.just(datetime.timezone.utc), _OFFSETS),
)

_ACCEPTED_EXTRAS = st.one_of(
    _DATETIMES,
    st.dates(),
    st.times(),
    st.uuids(),
    st.sampled_from(list(_Color)),
)

_REFUSED = st.one_of(
    st.decimals(allow_nan=False).map(decimal.Decimal),
    st.sets(st.integers(), max_size=3),
    st.frozensets(st.text(max_size=3), max_size=3),
    st.binary(max_size=4),
    st.binary(max_size=4).map(bytearray),
    st.timedeltas(),
    st.times(timezones=st.just(datetime.timezone.utc)),
    st.complex_numbers(allow_nan=False),
)

_PLAIN_LEAVES = st.one_of(_TEXT, _INTS, _FLOATS, st.booleans(), st.none(), _ACCEPTED_EXTRAS)
_LEAVES = _rarely(_REFUSED, _PLAIN_LEAVES)
_KEYS = _rarely(
    st.one_of(
        st.integers(min_value=-5, max_value=5),
        st.booleans(),
        st.none(),
        st.sampled_from(list(_Name)),
        _TEXT.map(_Key),
    ),
    _TEXT,
)


def _extend(children: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    return st.one_of(
        st.lists(children, max_size=5),
        st.lists(children, max_size=3).map(tuple),
        st.dictionaries(_KEYS, children, max_size=5),
        st.builds(_Row, children, children, children),
    )


_VALUES = st.recursive(_LEAVES, _extend, max_leaves=25)
_BODIES = st.dictionaries(st.text(max_size=8), _VALUES, max_size=4).map(
    lambda fields: {"namespace": "ns", "documents": [fields]}
)


def _orjson_default(value: Any) -> Any:
    if type(value) is datetime.time and value.tzinfo is None:
        return value.isoformat()
    if type(value) in (datetime.datetime, datetime.date, datetime.time):
        return orjson.loads(orjson.dumps(value))
    raise TypeError(f"Type is not JSON serializable: {type(value).__name__}")


def _plain_keys(value: Any, depth: int = 0) -> Any:
    """Return *value* with every ``str`` subclass dict key as a plain ``str``.

    Past the encoder's depth limit the value is returned as is, so a cyclic body
    still reaches orjson and is refused there.
    """
    if depth > 260:
        return value
    if type(value) is dict:
        return {
            str.__str__(key) if isinstance(key, str) else key: _plain_keys(item, depth + 1)
            for key, item in value.items()
        }
    if type(value) in (list, tuple):
        return type(value)(_plain_keys(item, depth + 1) for item in value)
    if type(value) is _Row:
        return _Row(*(_plain_keys(item, depth + 1) for item in (value.a, value.b, value._hidden)))
    return value


def _orjson_dumps(value: Any) -> bytes:
    encoded: bytes = orjson.dumps(
        _plain_keys(value), default=_orjson_default, option=orjson.OPT_PASSTHROUGH_DATETIME
    )
    return encoded


def _encode_with_orjson(body: Any) -> bytes:
    with mock.patch("pinecone._internal.http_client.dumps", _orjson_dumps):
        return _encode_json(body)


def _outcome(encode: Callable[[Any], bytes], body: Any) -> tuple[str, Any]:
    try:
        return "sent", encode(body)
    except (PineconeTypeError, PineconeValueError) as exc:
        return type(exc).__name__, exc.path


def _assert_same_encoding(body: Any) -> str:
    ours = _outcome(_encode_json, body)
    theirs = _outcome(_encode_with_orjson, body)
    if ours[0] != "sent" or theirs[0] != "sent":
        assert ours == theirs
        return ours[0]
    sent, expected = ours[1], theirs[1]
    if sent != expected:
        reasons = []
        for name, (_, normalize) in ENCODE_ALLOWLIST.items():
            if normalize(sent) != sent or normalize(expected) != expected:
                reasons.append(name)
            sent, expected = normalize(sent), normalize(expected)
        assert sent == expected, (ours[1], theirs[1])
        return f"sent, differing as {' and '.join(reasons)}"
    return "sent, identical bytes"


@_DIFFERENTIAL
@given(_BODIES)
def test_request_body_matches_orjson(body: Any) -> None:
    event(_assert_same_encoding(body))


@_DIFFERENTIAL
@given(_VALUES)
def test_any_value_matches_orjson(value: Any) -> None:
    event(_assert_same_encoding(value))


_SEARCH_DECIMALS = _rarely(
    st.one_of(
        st.decimals(allow_nan=True, allow_infinity=True),
        st.just(decimal.Decimal("1E+400")),
    ),
    st.one_of(
        st.decimals(allow_nan=False, allow_infinity=False),
        st.sampled_from(
            [decimal.Decimal(2**63 - 1), decimal.Decimal(2**63), decimal.Decimal("-0")]
        ),
    ),
)
_FILTER_DECIMAL = st.integers(min_value=0, max_value=3).flatmap(
    lambda n: _SEARCH_DECIMALS if n == 0 else st.none()
)


def _finite_as_float(value: decimal.Decimal) -> bool:
    return value.is_finite() and math.isfinite(float(value))


@_DIFFERENTIAL
@given(
    st.lists(_SEARCH_DECIMALS, min_size=1, max_size=4),
    st.lists(_SEARCH_DECIMALS, min_size=1, max_size=3),
    _SEARCH_DECIMALS,
    _FILTER_DECIMAL,
)
def test_decimals_in_score_by_and_fusion_are_sent_as_numbers(
    dense: list[decimal.Decimal],
    sparse: list[decimal.Decimal],
    weight: decimal.Decimal,
    in_filter: decimal.Decimal | None,
) -> None:
    body = _build_search_documents_body(
        score_by=[
            {"type": "dense_vector", "field": "v", "values": dense, "alias": "a"},
            {
                "type": "sparse_vector",
                "field": "s",
                "sparse_values": {"indices": list(range(len(sparse))), "values": sparse},
                "alias": "b",
            },
        ],
        top_k=5,
        include_fields=None,
        filter=None if in_filter is None else {"price": {"$eq": in_filter}},
        fusion={"type": "rrf", "clauses": {"a": {"weight": weight}, "b": {"weight": 1}}},
    )
    outcome = _assert_same_encoding(body)
    event(outcome)
    if in_filter is not None:
        assert outcome == "PineconeTypeError"
        assert _outcome(_encode_json, body)[1] == "filter.price.$eq"
    elif all(_finite_as_float(d) for d in [*dense, *sparse, weight]):
        assert outcome.startswith("sent")
    else:
        assert outcome == "PineconeValueError"


@pytest.mark.parametrize(
    "value",
    [
        {_Name.GENRE: "drama"},
        {_Key("year"): {_Key("$gte"): 2020}, "plain": [{_Name.EMPTY: None}]},
        [_Row({_Key("k"): 1}, ({_Name.GENRE: 1.5},))],
    ],
    ids=["str-enum-key", "nested-str-subclass-keys", "keys-inside-a-dataclass"],
)
def test_str_subclass_keys_are_sent_as_json_dumps_writes_them(value: Any) -> None:
    body = {"documents": [value]}
    assert _assert_same_encoding(body) == "sent, identical bytes"
    expected = json.dumps(body, separators=(",", ":"), ensure_ascii=False, default=vars)
    assert _encode_json(body) == expected.replace(',"_hidden":null', "").encode()


@pytest.mark.parametrize("depth", range(250, 259))
@pytest.mark.parametrize("container", ["list", "dict"])
def test_nesting_limit_matches_orjson(depth: int, container: str) -> None:
    value: Any = 1
    for _ in range(depth):
        value = [value] if container == "list" else {"a": value}
    _assert_same_encoding({"documents": [value]})


@_DIFFERENTIAL
@given(_VALUES, st.sampled_from(["dict", "list", "row"]))
def test_a_cyclic_body_is_refused_as_too_deep(value: Any, kind: str) -> None:
    loop: Any
    if kind == "dict":
        loop = {}
        loop["self"] = loop
        loop["value"] = value
    elif kind == "list":
        loop = []
        loop.append(loop)
        loop.append(value)
    else:
        loop = _Row(None, value)
        loop.a = loop
    body = {"documents": [loop]}
    with pytest.raises(PineconeValueError, match="more than 254 levels deep"):
        _encode_json(body)
    with pytest.raises((PineconeTypeError, PineconeValueError)):
        _encode_with_orjson(body)


@pytest.mark.parametrize(
    ("value", "path"),
    [
        (_Row(math.nan, 1), "documents[0].a"),
        (_Row(1, _Row(2, -math.inf)), "documents[0].b.b"),
        ([_Color.NAN], "documents[0][0]"),
    ],
    ids=["nan-field", "inf-in-nested-dataclass", "nan-enum-value"],
)
def test_a_non_finite_float_inside_a_wrapper_is_refused_at_its_path(value: Any, path: str) -> None:
    body = {"documents": [value]}
    with pytest.raises(PineconeValueError, match="not finite") as raised:
        _encode_json(body)
    assert raised.value.path == path
    _assert_same_encoding(body)


@pytest.mark.parametrize(
    ("value", "path"),
    [
        (_Row(decimal.Decimal("1.5"), 1), "documents[0].a"),
        (_Row(1, {"k": {1, 2}}), "documents[0].b.k"),
        ([_Row(1, _Row(b"x", 2))], "documents[0][0].b.a"),
    ],
    ids=["decimal-field", "set-in-dict-field", "bytes-in-nested-dataclass"],
)
def test_a_refused_value_inside_a_dataclass_is_named_by_its_path(value: Any, path: str) -> None:
    body = {"documents": [value]}
    with pytest.raises(PineconeTypeError) as raised:
        _encode_json(body)
    assert raised.value.path == path
    _assert_same_encoding(body)


_JSON_VALUES = st.recursive(
    st.one_of(
        st.text(max_size=12),
        st.integers(min_value=-(2**70), max_value=2**70),
        st.floats(allow_nan=False, allow_infinity=False),
        st.booleans(),
        st.none(),
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(max_size=8), children, max_size=5),
    ),
    max_leaves=25,
)


@st.composite
def _json_texts(draw: st.DrawFn) -> str:
    text = json.dumps(draw(_JSON_VALUES), ensure_ascii=draw(st.booleans()))
    mutation = draw(st.sampled_from(["none", "none", "truncate", "huge-int", "nan", "surrogate"]))
    if mutation == "truncate":
        return text[: draw(st.integers(min_value=0, max_value=len(text)))]
    if mutation == "huge-int":
        return f"[{text},{'9' * draw(st.integers(min_value=19, max_value=400))}]"
    if mutation == "nan":
        return f"[{text},NaN]"
    if mutation == "surrogate":
        return f'[{text},"\\ud800"]'
    return text


def _same_decoded(ours: Any, theirs: Any) -> bool:
    if isinstance(ours, dict):
        return (
            isinstance(theirs, dict)
            and list(ours) == list(theirs)
            and all(_same_decoded(ours[key], theirs[key]) for key in ours)
        )
    if isinstance(ours, list):
        return (
            isinstance(theirs, list)
            and len(ours) == len(theirs)
            and all(map(_same_decoded, ours, theirs))
        )
    if type(ours) is int and type(theirs) is float and not _INT64_MIN <= ours <= _UINT64_MAX:
        return float(ours) == theirs
    return type(ours) is type(theirs) and ours == theirs


def _holds_int_beyond_float(value: Any) -> bool:
    if isinstance(value, dict):
        return any(map(_holds_int_beyond_float, value.values()))
    if isinstance(value, list):
        return any(map(_holds_int_beyond_float, value))
    if type(value) is int:
        try:
            float(value)
        except OverflowError:
            return True
    return False


def _decode_allowance(ours: Any) -> str | None:
    if _holds_int_beyond_float(ours):
        return "int-beyond-float"
    return None


@_DIFFERENTIAL
@given(_json_texts())
def test_decoding_matches_orjson(text: str) -> None:
    try:
        ours: tuple[str, Any] = ("read", loads(text))
    except json.JSONDecodeError:
        ours = ("refused", None)
    try:
        theirs: tuple[str, Any] = ("read", orjson.loads(text))
    except json.JSONDecodeError:
        theirs = ("refused", None)
    event(f"decode: ours {ours[0]}, orjson {theirs[0]}")
    if ours[0] == "read" and theirs[0] == "refused":
        assert _decode_allowance(ours[1]) in DECODE_ALLOWLIST, text[:200]
        return
    assert ours[0] == theirs[0], text[:200]
    if ours[0] == "read":
        assert _same_decoded(ours[1], theirs[1]), text[:200]


def _nested_lists(depth: int) -> str:
    return "[" * depth + "]" * depth


def test_a_document_within_the_default_depth_decodes_like_orjson() -> None:
    text = _nested_lists(300)
    assert loads(text) == orjson.loads(text)


@contextlib.contextmanager
def _recursion_limit_at_most(limit: int) -> Iterator[None]:
    """Lower the recursion limit, never raise it: a higher one can overflow a small native stack."""
    saved = sys.getrecursionlimit()
    sys.setrecursionlimit(min(saved, limit))
    try:
        yield
    finally:
        sys.setrecursionlimit(saved)


def test_a_document_past_orjsons_depth_is_the_allowlisted_decode_difference() -> None:
    text = _nested_lists(1025)
    assert "deep-nesting" in DECODE_ALLOWLIST
    with pytest.raises(json.JSONDecodeError):
        orjson.loads(text)
    with _recursion_limit_at_most(1000):
        if sys.version_info >= (3, 12):
            value = loads(text)
            for _ in range(1024):
                value = value[0]
            assert value == []
        else:
            with pytest.raises(json.JSONDecodeError):
                loads(text)
