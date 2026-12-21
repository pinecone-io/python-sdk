"""Only the transport encodes a request body.

``_encode_json`` in ``pinecone/_internal/http_client.py`` refuses ``NaN`` and names the
field that holds it. A body encoded any other way reaches the server with ``null`` there.
The check finds each use of another JSON encoder in ``pinecone/`` outside the transport and
``json_codec.py``, which it is built on. A use that does not write a request is in
``EXEMPT``. Decoding is not covered: several adapters decode raw bytes on purpose.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._names import uses_of
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce

RULE = RULES["5"]

OWNERS = ("pinecone/_internal/http_client.py", "pinecone/_internal/json_codec.py")
ENCODERS = frozenset(
    {
        "json.dump",
        "json.dumps",
        "json.JSONEncoder",
        "msgspec.json.encode",
        "msgspec.json.Encoder",
        "pinecone._internal.json_codec.dumps",
    }
)

_OUTPUT = "writes JSON for the caller, not a request"
EXEMPT = {
    "pinecone/_internal/vector_factory.py: _render_metadata_value": "text of an error message",
    "pinecone/admin/admin.py: Admin._fetch_token": "a login body that holds only strings",
    "pinecone/models/batch.py: BatchError.to_json": _OUTPUT,
    "pinecone/models/batch.py: BatchResult.to_json": _OUTPUT,
    "pinecone/models/documents/document.py: _to_json": _OUTPUT,
    "pinecone/models/documents/requests.py: _typed_if_lossless": "compares two values",
}


def other_encoders(root: Path) -> list[tuple[str, str]]:
    """``(path: function, path:line  problem)`` for each encoder used outside the transport."""
    found = []
    for path in sorted((root / "pinecone").rglob("*.py")):
        rel = path.relative_to(root)
        if rel.as_posix() in OWNERS:
            continue
        is_package = path.stem == "__init__"
        module = ".".join((rel.parent if is_package else rel.with_suffix("")).parts)
        for owner, line, name in uses_of(ENCODERS, path.read_text("utf-8"), module, is_package):
            place = f"{rel.as_posix()}: {owner or 'module level'}"
            found.append((place, f"{rel.as_posix()}:{line}  uses {name}"))
    return found


def test_only_the_transport_encodes_a_request_body() -> None:
    violations, stale = without_listed(Path(__file__), EXEMPT, other_encoders(REPO_ROOT))
    enforce(
        RULE,
        violations,
        change="pass the body to self._http as json=, the way pinecone/client/collections.py "
        "does, or call _encode_json from pinecone/_internal/http_client.py if you need the "
        "bytes, the way pinecone/_internal/adapters/indexes_adapter.py does",
        exemption="add the file, the function and a reason to EXEMPT in this file",
        stale=stale,
    )


def _check(tmp_path: Path, source: str, rel: str = "pinecone/client/things.py") -> list[str]:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return [text.partition("  uses ")[2] for _, text in other_encoders(tmp_path)]


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("import msgspec\nmsgspec.json.encode({})\n", "msgspec.json.encode"),
        ("import msgspec.json as mj\nmj.encode({})\n", "msgspec.json.encode"),
        ("from msgspec import json\njson.encode({})\n", "msgspec.json.encode"),
        ("from msgspec.json import encode as e\ne({})\n", "msgspec.json.encode"),
        ("import msgspec\nmsgspec.json.Encoder().encode({})\n", "msgspec.json.Encoder"),
        ("import json\njson.dumps({})\n", "json.dumps"),
        (
            "def f():\n    from pinecone._internal.json_codec import dumps\n    return dumps({})\n",
            "pinecone._internal.json_codec.dumps",
        ),
        (
            "from .._internal import json_codec\njson_codec.dumps({})\n",
            "pinecone._internal.json_codec.dumps",
        ),
        (
            "from pinecone._internal.json_codec import dumps\nsend(encoder=dumps)\n",
            "pinecone._internal.json_codec.dumps",
        ),
    ],
)
def test_check_catches_another_encoder(tmp_path: Path, source: str, name: str) -> None:
    assert _check(tmp_path, source) == [name]


@pytest.mark.parametrize(
    "source",
    [
        "from pinecone._internal.http_client import _encode_json\n_encode_json({})\n",
        "import msgspec\nmsgspec.json.decode(b'{}')\nmsgspec.to_builtins({})\n",
        "from pinecone._internal.json_codec import loads\nloads(b'{}')\n",
        "def f(self):\n    self._http.post('/x', json={})\n",
        "'text'.encode()\n",
    ],
)
def test_check_accepts_the_shared_encoder_and_decoding(tmp_path: Path, source: str) -> None:
    assert _check(tmp_path, source) == []


@pytest.mark.parametrize("rel", OWNERS)
def test_the_transport_may_encode(tmp_path: Path, rel: str) -> None:
    assert _check(tmp_path, "import msgspec\nmsgspec.json.encode({})\n", rel) == []


def test_a_use_is_reported_by_the_function_that_holds_it(tmp_path: Path) -> None:
    source = "import json\nclass Things:\n    def make(self):\n        return json.dumps({})\n"
    _check(tmp_path, source)
    [(place, text)] = other_encoders(tmp_path)
    assert place == "pinecone/client/things.py: Things.make"
    assert text.startswith("pinecone/client/things.py:4  ")
