"""The SDK must not use orjson, at import time or later.

orjson carries advisories with no fixed release (PYSEC-2026-4403 through
PYSEC-2026-4406), so the SDK encodes and decodes JSON with msgspec instead.
Two checks, because each misses what the other catches: it is not a declared
dependency, and the modules that once used it still work in an interpreter
where importing it fails. The dev group installs orjson as a test oracle for
tests/unit/_internal/test_json_codec_vs_orjson.py, which is why the second check
blocks the import rather than relying on it being absent.
"""

from __future__ import annotations

import pytest

from tests.unit.architecture._child import findings_from
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce, where_text
from tests.unit.architecture.test_declared_dependencies import declared_runtime_dependencies

RULE = RULES["5"]
_USE_THE_CODEC = (
    "pass the body as json=, the way pinecone/client/collections.py does, and decode with "
    "loads from pinecone/_internal/json_codec.py, the way indexes_adapter.py does"
)


def test_orjson_is_not_a_declared_dependency() -> None:
    if "orjson" in declared_runtime_dependencies():
        at = where_text(REPO_ROOT / "pyproject.toml", '"orjson')
        enforce(
            RULE,
            [f"{at}  [project].dependencies declares orjson"],
            change=_USE_THE_CODEC,
        )


_WITHOUT_ORJSON = """
    import sys
    from pathlib import Path

    from tests.unit.architecture._child import raised_at
    from tests.unit.architecture._rules import where_text

    sys.modules["orjson"] = None
    try:
        from pinecone._internal.adapters import _decode, backups_adapter, indexes_adapter
        from pinecone._internal.http_client import _encode_json, _encode_ndjson
        from pinecone._internal.json_codec import loads
        from pinecone.admin import admin
        from pinecone.async_client import assistants as async_assistants
        from pinecone.client import assistants
        from pinecone.models.documents.document import Document

        http_client = "pinecone/_internal/http_client.py"
        codec = "pinecone/_internal/json_codec.py"
        document = "pinecone/models/documents/document.py"
        cases = [
            (http_client, "def _encode_json", _encode_json, {"a": [1, 2.5]}, b'{"a":[1,2.5]}'),
            (http_client, "def _encode_ndjson", _encode_ndjson, [{"_id": "x"}], b'{"_id":"x"}\\n'),
            (codec, "def loads", loads, '{"type":"start"}', {"type": "start"}),
            (document, "class Document", Document.to_json, Document({"_id": "d"}), '{"_id":"d"}'),
        ]
        for path, definition, function, argument, expected in cases:
            try:
                result = function(argument)
            except (ImportError, SyntaxError):
                raise
            except Exception as exc:
                result = exc
            if result != expected:
                at = where_text(Path(path), f"^{definition}[(:]")
                print(f"{at}  {definition} gives {result!r}, not {expected!r}")
    except ImportError as exc:
        if (exc.name or "").split(".")[0] != "orjson":
            raise
        print(f"{raised_at(exc)}  imports orjson")
"""


def test_sdk_works_where_orjson_cannot_be_imported() -> None:
    enforce(RULE, findings_from(_WITHOUT_ORJSON), change=_USE_THE_CODEC)


@pytest.mark.parametrize(
    "encoder", ["lambda body: json.dumps(body).encode()", "lambda body: None.dumps(body)"]
)
def test_a_second_json_encoder_is_reported_as_a_finding(encoder: str) -> None:
    replace_encoder = f"""
    import json
    from pinecone._internal import http_client
    http_client._encode_json = {encoder}
"""
    findings = findings_from(replace_encoder + _WITHOUT_ORJSON)
    assert all(line.startswith("pinecone/_internal/http_client.py:") for line in findings)
    assert "def _encode_json gives" in findings[0]
