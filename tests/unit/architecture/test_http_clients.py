"""Only the transport opens an HTTP client.

Retries, error mapping, timeouts and proxy settings live in ``HTTPClient`` and
``AsyncHTTPClient``. A client opened anywhere else silently goes without them. Contract C12
in ``test_import_layers.py`` covers the import of ``httpx``. This check covers the call, so
a file with a reason to import ``httpx`` still can't send a request with it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.architecture._names import calls_to, source_files
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce

RULE = RULES["5"]

TRANSPORT = "pinecone/_internal/http_client.py"
SENDERS = frozenset(
    f"httpx.{name}"
    for name in (
        *("AsyncClient", "Client", "delete", "get", "head", "options"),
        *("patch", "post", "put", "request", "stream"),
    )
)


def other_clients(root: Path) -> list[str]:
    """``path:line  problem`` for each client or one-off request outside the transport."""
    return [
        f"{source.path}:{call.lineno}  calls {name}"
        for source in source_files(root)
        if source.path != TRANSPORT
        for _, call, name in calls_to(SENDERS, source)
    ]


def test_only_the_transport_opens_an_http_client() -> None:
    enforce(RULE, other_clients(REPO_ROOT))


def test_scan_finds_the_clients_the_transport_opens() -> None:
    """Guard against a scan that walks no files and passes vacuously."""
    found = {
        (source.path, name)
        for source in source_files(REPO_ROOT)
        for _, _, name in calls_to(SENDERS, source)
    }
    assert {(TRANSPORT, "httpx.Client"), (TRANSPORT, "httpx.AsyncClient")} <= found


def _check(tmp_path: Path, source: str, rel: str = "pinecone/client/things.py") -> list[str]:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return other_clients(tmp_path)


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("import httpx\nclient = httpx.Client()\n", "httpx.Client"),
        ("import httpx as h\nclient = h.AsyncClient()\n", "httpx.AsyncClient"),
        ("from httpx import Client\nclient = Client()\n", "httpx.Client"),
        ("import httpx\nhttpx.post('https://example.com')\n", "httpx.post"),
        (
            "from httpx import Client\nClient()\ndef f():\n    from other import Client\n",
            "httpx.Client",
        ),
    ],
)
def test_check_catches_another_client(tmp_path: Path, source: str, name: str) -> None:
    assert _check(tmp_path, source) == [f"pinecone/client/things.py:2  calls {name}"]


@pytest.mark.parametrize(
    "source",
    [
        "import httpx\nurl = httpx.URL('https://example.com')\n",
        "import httpx\ndef f(client: httpx.Client) -> httpx.Response: ...\n",
        "class Things:\n    def get(self):\n        return self._http.get('/things')\n",
    ],
)
def test_check_accepts_other_uses_of_httpx(tmp_path: Path, source: str) -> None:
    assert _check(tmp_path, source) == []


def test_the_transport_may_open_a_client(tmp_path: Path) -> None:
    assert _check(tmp_path, "import httpx\nclient = httpx.Client()\n", TRANSPORT) == []
