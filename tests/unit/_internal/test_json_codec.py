"""The JSON codec keeps the values and refusals request bodies have always had.

Every request body and every streamed assistant chat chunk goes through
:mod:`pinecone._internal.json_codec`. These tests pin its output against a
reference built on the standard library, and pin each value it refuses or
accepts beyond plain JSON types to the error or value callers already rely on.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import decimal
import enum
import functools
import json
import math
import pickle
import re
import sys
import uuid
import zoneinfo
from collections.abc import Callable
from types import FrameType
from typing import Any
from unittest import mock

import httpx
import pytest
import respx
from hypothesis import given, settings
from hypothesis import strategies as st

from pinecone._internal import json_codec
from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import DATA_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient, _encode_json
from pinecone._internal.json_codec import JSONDecodeError, JSONEncodeError, dumps, loads
from pinecone.errors.exceptions import PineconeTypeError
from tests.unit.json_reference import format_float, reference_dumps

BASE_URL = "https://api.test.pinecone.io"

_DECIMAL_NAME = "Decimal" if decimal.Decimal.__flags__ & (1 << 9) else "decimal.Decimal"

# Bodies the SDK sends every day. Every float here is written the same way by
# the standard library, so ``json.dumps`` is a byte-for-byte reference.
PARITY_CORPUS: list[Any] = [
    {},
    [],
    {"vectors": [], "namespace": ""},
    {"vectors": [{"id": "v1", "values": [0.1, -0.25, 0.5, 1.0], "metadata": {"genre": "drama"}}]},
    {"vector": [0.012, -0.087, 0.153], "topK": 10, "includeMetadata": True},
    {"filter": {"genre": {"$in": ["comedy", "drama", 3, 4.5, True, None]}}},
    {"filter": {"$and": [{"year": {"$gte": 2020}}, {"$or": [{"a": 1}, {"b": {"$nin": []}}]}]}},
    {"nested": [[1, 2], [[3.5], []], [{"k": [[]]}]]},
    {"text": 'é — 中文 — 😀 — \u2028 — \x00 — \x1f — " — \\ — /', "ключ": "значение"},
    {"big": 2**63 - 1, "bigger": 2**64 - 1, "smallest": -(2**63), "zero": 0, "neg": -17},
    {"floats": [0.1, 2.5, -3.75, 123456.789, 1e-3, 0.0, -0.0, 3.141592653589793]},
    {"empty": {"list": [], "dict": {}, "str": ""}},
    {"documents": [{"_id": "d1", "body": "Roman aqueducts", "year": 2024, "tags": ["a", "b"]}]},
    {"tuple": (1, "two", 3.0)},
    [None, True, False, "x", 1, 1.5],
]


def _stdlib(body: Any) -> bytes:
    return json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()


@pytest.mark.parametrize("body", PARITY_CORPUS)
def test_ordinary_bodies_match_the_standard_library_byte_for_byte(body: Any) -> None:
    assert dumps(body) == _stdlib(body)
    assert _encode_json(body) == _stdlib(body)
    assert reference_dumps(body) == _stdlib(body)


@respx.mock
@pytest.mark.parametrize("body", PARITY_CORPUS)
def test_sync_client_sends_the_standard_library_bytes(body: Any) -> None:
    route = respx.post(f"{BASE_URL}/echo").mock(return_value=httpx.Response(200, json={}))
    client = HTTPClient(PineconeConfig(api_key="k", host=BASE_URL), DATA_PLANE_API_VERSION)
    client.post("/echo", json=body)
    assert route.calls[0].request.content == _stdlib(body)


@respx.mock
@pytest.mark.parametrize("body", PARITY_CORPUS)
async def test_async_client_sends_the_standard_library_bytes(body: Any) -> None:
    route = respx.post(f"{BASE_URL}/echo").mock(return_value=httpx.Response(200, json={}))
    client = AsyncHTTPClient(PineconeConfig(api_key="k", host=BASE_URL), DATA_PLANE_API_VERSION)
    try:
        await client.post("/echo", json=body)
    finally:
        await client.close()
    assert route.calls[0].request.content == _stdlib(body)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1e-05, b"0.00001"),
        (3e-05, b"0.00003"),
        (1.2e-07, b"1.2e-7"),
        (1e15, b"1000000000000000.0"),
        (9999999999999998.0, b"9999999999999998.0"),
        (5e-324, b"5e-324"),
        (-0.0, b"-0.0"),
    ],
)
def test_float_spelling(value: float, expected: bytes) -> None:
    assert dumps(value) == expected
    assert dumps({"v": [value]}) == b'{"v":[' + expected + b"]}"
    assert format_float(value).encode() == expected


@pytest.mark.parametrize("value", [1e16, -1.5e300, 1.7976931348623157e308])
def test_wide_floats_read_back_to_the_same_value(value: float) -> None:
    assert json.loads(dumps({"v": [value]})) == {"v": [value]}
    assert json.loads(dumps({"v": [value]})) == json.loads(reference_dumps({"v": [value]}))


_TEXT = st.text(alphabet=st.characters(exclude_categories=["Cs"]))
_JSON_VALUES = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-(2**63), max_value=2**64 - 1),
        st.floats(allow_nan=False, allow_infinity=False),
        _TEXT,
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(_TEXT, children),
    ),
    max_leaves=25,
)


@given(_JSON_VALUES)
@settings(max_examples=300, deadline=None)
def test_any_plain_body_matches_the_reference_and_reads_back(body: Any) -> None:
    encoded = dumps(body)
    assert json.loads(encoded) == json.loads(reference_dumps(body))
    assert json.loads(encoded) == body


class _Float(float):
    pass


_Pair = collections.namedtuple("_Pair", "a b")


class _Timestamp(datetime.datetime):
    pass


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (decimal.Decimal("1.5"), f"Type is not JSON serializable: {_DECIMAL_NAME}"),
        (b"ab", "Type is not JSON serializable: bytes"),
        (bytearray(b"ab"), "Type is not JSON serializable: bytearray"),
        (memoryview(b"ab"), "Type is not JSON serializable: memoryview"),
        ({1, 2}, "Type is not JSON serializable: set"),
        (frozenset([1]), "Type is not JSON serializable: frozenset"),
        (datetime.timedelta(days=1), "Type is not JSON serializable: datetime.timedelta"),
        (1j, "Type is not JSON serializable: complex"),
        (object(), "Type is not JSON serializable: object"),
        (_Float(1.5), "Type is not JSON serializable: _Float"),
        (_Pair(1, 2), "Type is not JSON serializable: _Pair"),
        (_Timestamp(2024, 1, 1), "Type is not JSON serializable: _Timestamp"),
        (
            datetime.time(1, 2, tzinfo=datetime.timezone.utc),
            "datetime.time must not have tzinfo set",
        ),
        (2**64, "Integer exceeds 64-bit range"),
        (-(2**63) - 1, "Integer exceeds 64-bit range"),
        ("\ud800", "str is not valid UTF-8: surrogates not allowed"),
    ],
)
def test_refused_values(value: Any, message: str) -> None:
    for body in (value, [value], {"k": value}, {"a": [1, {"b": value}]}):
        with pytest.raises(JSONEncodeError, match=f"^{re.escape(message)}$"):
            dumps(body)


class _Color(str, enum.Enum):
    RED = "red"


class _Key(str):
    pass


class _Rank(enum.IntEnum):
    LOW = 1


@pytest.mark.parametrize(
    "key", [1, 1.5, True, None, _Rank.LOW, uuid.UUID(int=1), (1,), "\ud800", _Key("\ud800")]
)
def test_refused_dict_keys(key: Any) -> None:
    message = (
        "str is not valid UTF-8: surrogates not allowed"
        if key == "\ud800"
        else "Dict key must be str"
    )
    with pytest.raises(JSONEncodeError, match=rf"^{re.escape(message)}$"):
        dumps({"outer": {key: 1}})


_STR_SUBCLASS_KEYED: list[Any] = [
    {_Color.RED: 1},
    {_Key("k"): 1},
    {"outer": {_Color.RED: [{_Key("é"): None}]}, "plain": True},
    [{_Key("a"): 1, "b": 2}],
    {_Key("k"): 1.5, "when": datetime.date(2024, 1, 2)},
]


@pytest.mark.parametrize("body", _STR_SUBCLASS_KEYED)
def test_str_subclass_dict_keys_are_written_as_their_string(body: Any) -> None:
    expected = json.dumps(body, separators=(",", ":"), ensure_ascii=False, default=str)
    assert dumps(body) == expected.encode()
    assert all(type(key) is str for key in _keys(loads(dumps(body))))


def _keys(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return [*value, *(key for item in value.values() for key in _keys(item))]
    if isinstance(value, list):
        return [key for item in value for key in _keys(item)]
    return []


def _nested(depth: int) -> Any:
    value: Any = []
    for _ in range(depth - 1):
        value = [value]
    return value


def test_nesting_limit_is_254_containers() -> None:
    assert dumps(_nested(254)) == b"[" * 254 + b"]" * 254
    for body in (_nested(255), {"x": _nested(254)}, _nested(5000)):
        with pytest.raises(JSONEncodeError, match=r"^Recursion limit reached$"):
            dumps(body)


def test_the_first_refused_value_in_document_order_is_reported() -> None:
    with pytest.raises(JSONEncodeError, match="surrogates"):
        dumps({"a": "\ud800", "b": 2**64})
    with pytest.raises(JSONEncodeError, match="64-bit"):
        dumps({"b": 2**64, "a": "\ud800"})
    with pytest.raises(JSONEncodeError, match="Dict key"):
        dumps({"x": {1: decimal.Decimal(1)}})


def test_numpy_values_are_refused() -> None:
    np = pytest.importorskip("numpy")
    for value, name in [
        (np.float64(1.5), "numpy.float64"),
        (np.float32(1.5), "numpy.float32"),
        (np.int64(3), "numpy.int64"),
        (np.array([1.0]), "numpy.ndarray"),
    ]:
        with pytest.raises(
            JSONEncodeError, match=rf"^Type is not JSON serializable: {re.escape(name)}$"
        ):
            dumps({"values": [value]})


def test_decimal_in_a_request_body_is_a_pinecone_type_error_naming_the_field() -> None:
    with pytest.raises(PineconeTypeError) as excinfo:
        _encode_json({"documents": [{"_id": "a", "price": decimal.Decimal("9.99")}]})
    assert excinfo.value.path == "documents[0].price"
    assert "value of type Decimal is not JSON-serializable" in str(excinfo.value)
    assert f"Type is not JSON serializable: {_DECIMAL_NAME}" in str(excinfo.value)


def test_a_container_shared_by_siblings_is_sent_once_per_place() -> None:
    shared = {"genre": "drama"}
    body = {"filter": {"$or": [shared, shared, [shared, shared]]}}
    assert dumps(body) == _stdlib(body)


@dataclasses.dataclass
class _Point:
    x: int
    tags: list[str]
    _hidden: str = "never sent"


class _Level(enum.IntEnum):
    HIGH = 3


class _Shape(enum.Enum):
    SQUARE = ("sides", [1, 2])


class _Count(int):
    pass


class _Ordered(dict):  # type: ignore[type-arg]
    pass


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (datetime.datetime(2024, 1, 2, 3, 4, 5), b'"2024-01-02T03:04:05"'),
        (datetime.datetime(2024, 1, 2, 3, 4, 5, 6), b'"2024-01-02T03:04:05.000006"'),
        (
            datetime.datetime(2024, 1, 2, tzinfo=datetime.timezone.utc),
            b'"2024-01-02T00:00:00+00:00"',
        ),
        (
            datetime.datetime(2024, 1, 2, tzinfo=zoneinfo.ZoneInfo("UTC")),
            b'"2024-01-02T00:00:00+00:00"',
        ),
        (
            datetime.datetime(
                2024, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=5, seconds=30))
            ),
            b'"2024-01-01T00:00:00+05:01"',
        ),
        (
            datetime.datetime(
                2024, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=5, seconds=29))
            ),
            b'"2024-01-01T00:00:00+05:00"',
        ),
        (
            datetime.datetime(
                2024, 1, 1, tzinfo=datetime.timezone(-datetime.timedelta(hours=5, seconds=30))
            ),
            b'"2024-01-01T00:00:00-05:01"',
        ),
        (
            datetime.datetime(
                2000,
                1,
                1,
                tzinfo=datetime.timezone(datetime.timedelta(days=-1, seconds=2970, microseconds=1)),
            ),
            b'"2000-01-01T00:00:00-23:11"',
        ),
        (
            datetime.datetime(2024, 6, 1, tzinfo=zoneinfo.ZoneInfo("America/New_York")),
            b'"2024-06-01T00:00:00-04:00"',
        ),
        (datetime.date(2024, 5, 6), b'"2024-05-06"'),
        (datetime.time(1, 2, 3, 4), b'"01:02:03.000004"'),
        (uuid.UUID(int=5), b'"00000000-0000-0000-0000-000000000005"'),
        (_Color.RED, b'"red"'),
        (_Level.HIGH, b"3"),
        (_Shape.SQUARE, b'["sides",[1,2]]'),
        (_Key("k"), b'"k"'),
        (_Count(7), b"7"),
        (_Ordered(a=1), b'{"a":1}'),
        (_Point(1, ["a"]), b'{"x":1,"tags":["a"]}'),
        (collections.OrderedDict(b=1, a=2), b'{"b":1,"a":2}'),
    ],
)
def test_accepted_values(value: Any, expected: bytes) -> None:
    assert dumps(value) == expected
    assert dumps({"k": [value]}) == b'{"k":[' + expected + b"]}"


@dataclasses.dataclass(slots=True)
class _Slotted:
    x: int
    late: int = dataclasses.field(init=False)


def test_a_slot_never_set_is_left_out() -> None:
    value = _Slotted(1)
    assert dumps(value) == b'{"x":1}'
    value.late = 2
    assert dumps(value) == b'{"x":1,"late":2}'


class _ZoneThatChangesTheBody(datetime.tzinfo):
    def __init__(self, change: Callable[[], object]) -> None:
        self._change = change

    def utcoffset(self, dt: datetime.datetime | None) -> datetime.timedelta:
        self._change()
        return datetime.timedelta(0)

    def dst(self, dt: datetime.datetime | None) -> None:
        return None

    def tzname(self, dt: datetime.datetime | None) -> str:
        return "UTC"


@pytest.mark.parametrize(
    "change",
    [
        lambda body: body["meta"].update(new=1),
        lambda body: body["meta"].pop("last"),
        lambda body: body["meta"]["list"].pop(0),
        lambda body: body["tags"].append(decimal.Decimal(1)),
    ],
    ids=["add-key", "remove-key", "remove-item", "append-to-a-list-already-read"],
)
def test_a_body_changed_while_it_is_encoded_is_sent_as_it_was(
    change: Callable[[dict[str, Any]], object],
) -> None:
    when = datetime.datetime(2026, 1, 2, tzinfo=_ZoneThatChangesTheBody(lambda: change(body)))
    body: dict[str, Any] = {"tags": ["a"], "meta": {"list": [when, "b", "c"], "last": 1}}
    assert loads(dumps(body)) == {
        "tags": ["a"],
        "meta": {"list": ["2026-01-02T00:00:00+00:00", "b", "c"], "last": 1},
    }


@dataclasses.dataclass
class _Shared:
    x: int
    y: int


def _dumps_changing_the_body_at(step: int, body: Any, change: Callable[[], object]) -> bytes | None:
    """Encode *body*, calling *change* at the given step of the codec's own code.

    A step is any call or return the interpreter reports there, which is where another
    thread could take over. Returns ``None`` once *step* is past the last one.
    """
    seen = 0

    def hook(frame: FrameType, event: str, arg: object) -> None:
        nonlocal seen
        if frame.f_code.co_filename != json_codec.__file__:
            return
        if seen == step:
            sys.setprofile(None)
            change()
        seen += 1

    saved = sys.getprofile()
    sys.setprofile(hook)
    try:
        encoded = dumps(body)
    finally:
        sys.setprofile(saved)
    return encoded if seen > step else None


@pytest.mark.parametrize("extra", [None, datetime.date(2026, 1, 2)], ids=["plain", "with-a-date"])
@pytest.mark.parametrize(
    "change",
    [
        lambda meta, numbers, row: meta.update(new=1),
        lambda meta, numbers, row: meta.pop("a"),
        lambda meta, numbers, row: numbers.append("text"),
        lambda meta, numbers, row: numbers.clear(),
        lambda meta, numbers, row: setattr(row, "z", 1),
        lambda meta, numbers, row: delattr(row, "y"),
    ],
    ids=["add-key", "remove-key", "append", "clear", "add-attribute", "remove-attribute"],
)
def test_a_body_changed_at_any_step_of_the_encode_is_still_sent(
    change: Callable[[dict[str, Any], list[Any], _Shared], object], extra: Any
) -> None:
    step = 0
    while True:
        meta = {"a": 1, "b": extra, "c": [1, "x"]}
        numbers: list[Any] = list(range(100))
        row = _Shared(1, 2)
        body = {"documents": [{"meta": meta, "numbers": numbers, "row": row if extra else None}]}
        encoded = _dumps_changing_the_body_at(
            step, body, functools.partial(change, meta, numbers, row)
        )
        if encoded is None:
            break
        assert loads(encoded)["documents"][0].keys() == {"meta", "numbers", "row"}
        step += 1
    assert step > 20


def test_out_of_range_int_subclass_is_refused() -> None:
    with pytest.raises(JSONEncodeError, match="64-bit"):
        dumps([_Count(2**64)])


def test_decode_reads_plain_json() -> None:
    assert loads(b'{"a":[1,2.5,"x",null,true],"b":{}}') == {
        "a": [1, 2.5, "x", None, True],
        "b": {},
    }
    assert loads('{"é":"😀"}') == {"é": "😀"}
    assert loads(bytearray(b"[1]")) == [1]
    assert loads(memoryview(b"[2]")) == [2]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (b"18446744073709551615", 18446744073709551615),
        (b"-9223372036854775808", -9223372036854775808),
        (b"18446744073709551616", 18446744073709551616),
        (b'{"n":[123456789012345678901234567890]}', {"n": [123456789012345678901234567890]}),
        (b'"1234567890123456789012"', "1234567890123456789012"),
        (b"1.0000000000000000000000001", 1.0),
        (b"1e0000000000000000000001", 10.0),
    ],
)
def test_decode_reads_numbers_as_their_json_values(text: bytes, expected: Any) -> None:
    result = loads(text)
    assert result == expected
    assert type(result) is type(expected)
    assert loads(text.decode()) == expected


@pytest.mark.parametrize(
    "text",
    [
        b"",
        b" ",
        b"NaN",
        b"Infinity",
        b"[1,]",
        b'{"a":1}x',
        b'"\\ud800"',
        b'{"a":"\xff"}',
        b"\xef\xbb\xbf{}",
        b"1e400",
        b"1" * 5000,
    ],
)
def test_decode_refuses_what_it_cannot_read(text: bytes) -> None:
    with pytest.raises(JSONDecodeError) as excinfo:
        loads(text)
    assert isinstance(excinfo.value, json.JSONDecodeError)
    assert isinstance(excinfo.value, ValueError)


class _PreV021DecodeError(Exception):
    """``msgspec.DecodeError`` before 0.21.0, which did not subclass ``ValueError``."""


@pytest.mark.parametrize("text", [b"<html>Too Many Requests</html>", b""])
def test_decode_reads_a_decode_error_that_is_not_a_value_error(text: bytes) -> None:
    def decode(data: Any) -> Any:
        raise _PreV021DecodeError("JSON is malformed: invalid character (byte 0)")

    old_msgspec = mock.Mock(DecodeError=_PreV021DecodeError)
    old_msgspec.json.decode = decode
    with (
        mock.patch.object(json_codec, "msgspec", old_msgspec),
        pytest.raises(JSONDecodeError, match="malformed") as excinfo,
    ):
        loads(text)
    assert isinstance(excinfo.value.__cause__, _PreV021DecodeError)


def test_decode_error_survives_pickling() -> None:
    with pytest.raises(JSONDecodeError) as excinfo:
        loads(b"[1,")
    restored = pickle.loads(pickle.dumps(excinfo.value))  # noqa: S301 - raised just above
    assert type(restored) is JSONDecodeError
    assert restored.msg == excinfo.value.msg


def test_decode_keeps_non_finite_floats_out() -> None:
    assert math.isfinite(loads(b"1e308"))
