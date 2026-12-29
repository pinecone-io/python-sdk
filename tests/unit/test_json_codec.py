"""Contract tests for the JSON codec every request body and REST response goes through."""

from __future__ import annotations

import asyncio
import collections
import datetime
import decimal
import enum
import json
import math
import uuid
from typing import Any
from unittest import mock

import pytest

from pinecone import _json_codec
from pinecone._json_codec import JSONDecodeError, dumps, loads
from pinecone.config.openapi_configuration import Configuration
from pinecone.openapi_support.api_client_utils import parameters_to_multipart
from pinecone.openapi_support.asyncio_api_client import AsyncioApiClient
from pinecone.openapi_support.deserializer import Deserializer
from pinecone.openapi_support.rest_urllib3 import Urllib3RestClient

BODIES: list[Any] = [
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
    {"tuple": (1, "two", 3.0)},
    [None, True, False, "x", 1, 1.5],
]


class _Color(str, enum.Enum):
    RED = "red"


class _Level(enum.IntEnum):
    HIGH = 3


class _Key(str):
    pass


@pytest.mark.parametrize("body", BODIES)
def test_bodies_are_compact_utf8_and_read_back(body: Any) -> None:
    encoded = dumps(body)
    assert type(encoded) is bytes
    assert encoded == json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert loads(encoded) == json.loads(json.dumps(body))


def test_output_has_no_padding_no_escapes_and_keeps_key_order() -> None:
    assert dumps({"b": [1, 2.5], "a": "é😀"}) == '{"b":[1,2.5],"a":"é😀"}'.encode("utf-8")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1e-05, b"1e-05"),
        (1.2e-07, b"1.2e-07"),
        (5e-324, b"5e-324"),
        (1e16, b"1e+16"),
        (0.0001, b"0.0001"),
        (-0.0, b"-0.0"),
    ],
)
def test_float_spelling(value: float, expected: bytes) -> None:
    assert dumps([value]) == b"[" + expected + b"]"
    assert loads(expected) == value


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_written_as_null(value: float) -> None:
    assert dumps(value) == b"null"
    body = {"b": [value, 1.5, (value, "x")], "a": {"k": value, "n": None}, "é": 1}
    assert dumps(body) == '{"b":[null,1.5,[null,"x"]],"a":{"k":null,"n":null},"é":1}'.encode(
        "utf-8"
    )
    assert body["a"]["k"] is value


def test_a_non_finite_float_does_not_hide_a_refused_value() -> None:
    for refused in (object(), "\ud800", {(1,): 1}, {math.nan: 1}):
        with pytest.raises(TypeError):
            dumps({"a": math.nan, "b": refused})


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (1, "1"),
        (1.5, "1.5"),
        (True, "true"),
        (None, "null"),
        (_Level.HIGH, "3"),
        (_Color.RED, "red"),
        (_Key("k"), "k"),
    ],
)
def test_dict_keys_are_written_as_strings(key: Any, expected: str) -> None:
    assert dumps({"outer": {key: 1}}) == f'{{"outer":{{"{expected}":1}}}}'.encode()


@pytest.mark.parametrize("value", [2**64, -(2**63) - 1, 2**200])
def test_integers_wider_than_64_bits_are_written_out(value: int) -> None:
    assert dumps([value]) == f"[{value}]".encode()
    assert loads(dumps([value])) == [value]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_Color.RED, b'"red"'),
        (_Level.HIGH, b"3"),
        (_Key("k"), b'"k"'),
        (collections.OrderedDict(b=1, a=2), b'{"b":1,"a":2}'),
    ],
)
def test_subclasses_of_json_types_are_written_as_their_value(value: Any, expected: bytes) -> None:
    assert dumps({"k": [value]}) == b'{"k":[' + expected + b"]}"


@pytest.mark.parametrize(
    "value",
    [
        decimal.Decimal("1.5"),
        b"ab",
        bytearray(b"ab"),
        {1, 2},
        datetime.datetime(2024, 1, 2),
        datetime.timedelta(days=1),
        uuid.UUID(int=5),
        1j,
        object(),
        "\ud800",
        {(1,): 1},
        {"\ud800": 1},
    ],
)
def test_refused_values(value: Any) -> None:
    for body in (value, [value], {"k": {"n": value}}):
        with pytest.raises(TypeError):
            dumps(body)


def test_cyclic_and_very_deep_bodies_are_refused() -> None:
    loop: list[Any] = []
    loop.append(loop)
    deep: list[Any] = []
    for _ in range(200_000):
        deep = [deep]
    for body in (loop, deep):
        with pytest.raises(TypeError):
            dumps(body)


def test_decode_reads_every_input_type() -> None:
    expected = {"é": [1, 2.5, "😀", None, True], "b": {}}
    text = '{"é":[1,2.5,"😀",null,true],"b":{}}'
    data = text.encode("utf-8")
    for document in (text, data, bytearray(data), memoryview(data)):
        assert loads(document) == expected


@pytest.mark.parametrize(
    "text",
    [
        b"",
        b" ",
        b"NaN",
        b"[Infinity]",
        b'{"a":-Infinity}',
        b"[1,]",
        b'{"a":1}x',
        b"<html>Too Many Requests</html>",
        b'{"a":"\xff"}',
        b"\xef\xbb\xbf{}",
        b"[" * 200_000,
    ],
    ids=lambda text: repr(text[:20]),
)
def test_decode_refuses_what_it_cannot_read(text: bytes) -> None:
    with pytest.raises(JSONDecodeError) as excinfo:
        loads(text)
    assert isinstance(excinfo.value, json.JSONDecodeError)
    assert isinstance(excinfo.value, ValueError)


def test_deserializer_returns_a_body_that_is_not_json_unchanged() -> None:
    for text in ("upstream error", "[" * 200_000):
        response = mock.Mock(data=text)
        assert Deserializer.deserialize(response, (str,), Configuration(), True) == text


def _sent_body(headers: dict[str, str], body: Any) -> Any:
    client = Urllib3RestClient(Configuration())
    with mock.patch.object(client.pool_manager, "request") as request:
        request.return_value = mock.Mock(status=200, data=b"{}", headers={}, reason="OK")
        client.request("POST", "https://example.test", headers=headers, body=body)
    return request.call_args.kwargs["body"]


def test_urllib3_client_sends_compact_json() -> None:
    assert _sent_body({}, {"a": [1, 1e-05], "é": None}) == '{"a":[1,1e-05],"é":null}'


def test_urllib3_client_sends_one_compact_document_per_ndjson_line() -> None:
    headers = {"Content-Type": "application/x-ndjson"}
    assert _sent_body(headers, [{"_id": "1", "t": "é"}, {"_id": "2"}]) == (
        '{"_id":"1","t":"é"}\n{"_id":"2"}'
    )


def test_urllib3_client_sends_null_for_nan() -> None:
    documents = [{"text": "a", "price": math.nan}, {"text": "b", "price": 2.5}]
    expected = '{"text":"a","price":null}', '{"text":"b","price":2.5}'
    assert _sent_body({}, {"documents": documents}) == f'{{"documents":[{",".join(expected)}]}}'
    ndjson = {"Content-Type": "application/x-ndjson"}
    assert _sent_body(ndjson, documents) == "\n".join(expected)


def _aiohttp_sent_body(headers: dict[str, str], body: Any) -> Any:
    pytest.importorskip("aiohttp_retry")
    from pinecone.openapi_support.rest_aiohttp import AiohttpRestClient

    async def send() -> Any:
        client = AiohttpRestClient(Configuration())
        response = mock.Mock(status=200, headers={}, reason="OK")
        response.read = mock.AsyncMock(return_value=b"{}")
        context = mock.MagicMock()
        context.__aenter__ = mock.AsyncMock(return_value=response)
        try:
            with mock.patch.object(client._retry_client, "request", return_value=context) as sent:
                await client.request("POST", "https://example.test", headers=headers, body=body)
        finally:
            await client.close()
        return sent.call_args.kwargs["data"]

    return asyncio.run(send())


def test_aiohttp_client_sends_compact_json() -> None:
    expected = '{"a":[1,1e-05],"é":null}'.encode("utf-8")
    assert _aiohttp_sent_body({}, {"a": [1, 1e-05], "é": None}) == expected


def test_aiohttp_client_sends_one_compact_document_per_ndjson_line() -> None:
    headers = {"Content-Type": "application/x-ndjson"}
    assert _aiohttp_sent_body(headers, [{"_id": "1", "t": "é"}, {"_id": "2"}]) == (
        '{"_id":"1","t":"é"}\n{"_id":"2"}'
    )


def test_aiohttp_client_sends_null_for_nan() -> None:
    documents = [{"text": "a", "price": math.nan}, {"text": "b", "price": 2.5}]
    expected = '{"text":"a","price":null}', '{"text":"b","price":2.5}'
    body = _aiohttp_sent_body({}, {"documents": documents})
    assert body == f'{{"documents":[{",".join(expected)}]}}'.encode()
    ndjson = {"Content-Type": "application/x-ndjson"}
    assert _aiohttp_sent_body(ndjson, documents) == "\n".join(expected)


def test_multipart_parts_are_compact_json() -> None:
    params = {"meta": {"a": [1, 2], "é": True}}
    expected = '{"a":[1,2],"é":true}'.encode("utf-8")
    (sync_part,) = parameters_to_multipart(params, dict)
    (async_part,) = AsyncioApiClient.parameters_to_multipart(mock.Mock(), params, dict)
    assert sync_part.data == expected
    assert async_part.data == expected


def test_decode_error_is_the_standard_library_class() -> None:
    assert _json_codec.JSONDecodeError is json.JSONDecodeError
