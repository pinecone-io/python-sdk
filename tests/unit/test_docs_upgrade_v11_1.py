"""Executes the code blocks in ``docs/migration/v11-1-upgrade.md``.

The blocks are read out of the page and run in order in one namespace, the way
the page tells a reader to run them, against a stubbed control and data plane.
A top-level statement followed by a ``# SomeError: message`` comment must raise
that exception with a message starting with the comment's text; every other
statement must run cleanly. The block labelled as 11.0.0 behaviour is not run in
sequence: it shows an error the current SDK no longer raises, and a separate
test shows its handler now misses the server's refusal.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import pinecone
from tests.factories import make_index_response

GUIDE = Path(__file__).resolve().parents[2] / "docs/migration/v11-1-upgrade.md"
EARLIER_BEHAVIOUR = "# 11.0.0 behaviour"
EXPECTED = re.compile(r"# (\w+Error): (.*)")

CONTROL = "https://api.pinecone.io"
INDEX = make_index_response(name="product-search")
DATA = f"https://{INDEX['host']}"
UNKNOWN_CLAUSE_KEY = {
    "error": {
        "code": "INVALID_ARGUMENT",
        "message": "score_by[0]: 'boost' is not a key of a 'score_by' clause.",
    },
    "status": 400,
}


def _blocks() -> list[str]:
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(), re.DOTALL)
    assert blocks, f"no python blocks found in {GUIDE}"
    return blocks


BLOCKS = _blocks()


def _data_plane(request: httpx.Request) -> httpx.Response:
    if not request.url.path.endswith("/documents/search"):
        raise AssertionError(f"the page reached an unstubbed data-plane route: {request.url}")
    if any("boost" in clause for clause in json.loads(request.content)["score_by"]):
        return httpx.Response(400, json=UNKNOWN_CLAUSE_KEY)
    return httpx.Response(
        200, json={"matches": [], "namespace": "products", "usage": {"read_units": 1}}
    )


@pytest.fixture
def stubs() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{CONTROL}/indexes/product-search").mock(
            return_value=httpx.Response(200, json=INDEX)
        )
        router.route(url__startswith=DATA).mock(side_effect=_data_plane)
        yield router


def _expectation(lines: list[str], stmt: ast.stmt) -> tuple[type[BaseException], str] | None:
    end = stmt.end_lineno or stmt.lineno
    following = lines[end] if end < len(lines) else ""
    match = EXPECTED.fullmatch(following.strip())
    if match is None:
        return None
    name, message = match.groups()
    cls = getattr(pinecone, name, None) or getattr(builtins, name)
    return cls, message


def _run_block(source: str, namespace: dict[str, Any]) -> int:
    lines = source.splitlines()
    checked = 0
    for stmt in ast.parse(source).body:
        code = compile(ast.Module(body=[stmt], type_ignores=[]), str(GUIDE), "exec")
        expected = _expectation(lines, stmt)
        if expected is None:
            exec(code, namespace)  # noqa: S102
            continue
        cls, message = expected
        with pytest.raises(cls) as excinfo:
            exec(code, namespace)  # noqa: S102
        assert str(excinfo.value).startswith(message), str(excinfo.value)
        checked += 1
    return checked


def _searches(router: respx.MockRouter) -> list[list[dict[str, Any]]]:
    return [
        json.loads(call.request.content)["score_by"]
        for call in router.calls
        if call.request.url.path.endswith("/documents/search")
    ]


def test_every_block_runs_in_order_as_the_page_says(
    stubs: respx.MockRouter, capsys: pytest.CaptureFixture[str]
) -> None:
    namespace: dict[str, Any] = {}
    run = [source for source in BLOCKS if not source.startswith(EARLIER_BEHAVIOUR)]
    checked = sum(_run_block(source, namespace) for source in run)
    assert checked == sum(
        1 for source in run for line in source.splitlines() if EXPECTED.fullmatch(line.strip())
    ), "an expected-error comment was not attached to the statement before it"
    assert capsys.readouterr().out.split() == ["INVALID_ARGUMENT", "trail", "True", "2", "trail"]
    boost, converted = _searches(stubs)
    assert boost == [{"type": "text", "fields": ["title"], "query": "trail", "boost": 2}]
    assert converted[0]["values"] == [0.012, -0.087, 0.153]


def test_the_11_0_handler_misses_the_server_refusal(stubs: respx.MockRouter) -> None:
    namespace: dict[str, Any] = {}
    _run_block(BLOCKS[0], namespace)
    earlier = next(s for s in BLOCKS if s.startswith(EARLIER_BEHAVIOUR))
    with pytest.raises(pinecone.ApiError) as excinfo:
        exec(compile(earlier, str(GUIDE), "exec"), namespace)  # noqa: S102
    assert excinfo.value.status_code == 400


@pytest.mark.parametrize(
    "clause",
    [
        {"type": "text", "fields": ["title"]},
        {"type": "text", "query": 123, "fields": ["title"]},
        {"type": "dense_vector", "field": "embedding", "values": []},
        {"type": "text", "query": "trail", "field": "title", "fields": ["title"]},
    ],
    ids=["missing-key", "wrong-type", "empty-values", "field-and-fields"],
)
def test_a_malformed_dict_clause_is_sent_as_the_page_says(
    stubs: respx.MockRouter, clause: dict[str, Any]
) -> None:
    namespace: dict[str, Any] = {}
    _run_block(BLOCKS[0], namespace)
    namespace["index"].documents.search(namespace="products", top_k=5, score_by=[clause])
    assert _searches(stubs) == [[clause]]
