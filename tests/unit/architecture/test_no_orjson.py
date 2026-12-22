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

import subprocess
import sys
import textwrap
from pathlib import Path

from tests.unit.architecture.test_declared_dependencies import declared_runtime_dependencies

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_orjson_is_not_a_declared_dependency() -> None:
    assert "orjson" not in declared_runtime_dependencies()


_WITHOUT_ORJSON = textwrap.dedent(
    """
    import sys
    sys.modules["orjson"] = None
    from pinecone._internal.adapters import _decode, backups_adapter, indexes_adapter
    from pinecone._internal.http_client import _encode_json, _encode_ndjson
    from pinecone._internal.json_codec import loads
    from pinecone.admin import admin
    from pinecone.async_client import assistants as async_assistants
    from pinecone.client import assistants
    from pinecone.models.documents.document import Document
    assert _encode_json({"a": [1, 2.5]}) == b'{"a":[1,2.5]}'
    assert _encode_ndjson([{"_id": "x"}]) == b'{"_id":"x"}\\n'
    assert loads('{"type":"message_start"}') == {"type": "message_start"}
    assert Document({"_id": "d", "n": 1}).to_json() == '{"_id":"d","n":1}'
    assert "orjson" not in {name.split(".")[0] for name, mod in sys.modules.items() if mod}
    """
)


def test_sdk_works_where_orjson_cannot_be_imported() -> None:
    result = subprocess.run(  # noqa: S603 — fixed argv
        [sys.executable, "-E", "-s", "-c", _WITHOUT_ORJSON],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-3000:]
