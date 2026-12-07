"""The unit suite's network guard (``_no_network_session`` in conftest.py).

Every address here is refused before a packet leaves: ``192.0.2.1`` is in
TEST-NET-1 and ``example.invalid`` can never resolve, so even a broken guard
sends nothing anywhere real.
"""

from __future__ import annotations

import socket
import threading
from pathlib import Path

import httpx
import pytest

pytest_plugins = ("pytester",)


def test_dns_lookup_of_a_remote_host_is_refused(network_refusals: list[str]) -> None:
    with pytest.raises(RuntimeError, match=r"refused DNS lookup of 'api\.example\.invalid'"):
        socket.getaddrinfo("api.example.invalid", 443)
    assert len(network_refusals) == 1
    network_refusals.clear()


@pytest.mark.parametrize("host", ["192.0.2.1", "2001:db8::1", "::ffff:192.0.2.1"])
def test_connect_to_a_remote_address_is_refused(host: str, network_refusals: list[str]) -> None:
    family = socket.AF_INET if "." in host and ":" not in host else socket.AF_INET6
    with socket.socket(family) as sock, pytest.raises(RuntimeError, match="refused connect to"):
        sock.connect((host, 443))
    with socket.socket(family) as sock, pytest.raises(RuntimeError, match="refused connect to"):
        sock.connect_ex((host, 443))
    network_refusals.clear()


def test_http_client_request_to_a_remote_host_is_refused(network_refusals: list[str]) -> None:
    """The refusal surfaces through httpx rather than being retried away.

    ``trust_env=False`` so a proxy in the developer's environment cannot
    stand in for the lookup this test is about.
    """
    with (
        httpx.Client(trust_env=False) as client,
        pytest.raises(RuntimeError, match=r"api\.example\.invalid"),
    ):
        client.get("https://api.example.invalid/indexes")
    network_refusals.clear()


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.8.9.10", "::1", None])
def test_local_lookups_are_allowed(host: str | None) -> None:
    try:
        socket.getaddrinfo(host, 80, type=socket.SOCK_STREAM)
    except socket.gaierror:
        pass  # this machine may lack an IPv6 loopback; the guard let it through


def test_loopback_connect_is_allowed() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        accepted = threading.Thread(target=lambda: server.accept()[0].close())
        accepted.start()
        with socket.create_connection(("localhost", port), timeout=5):
            pass
        accepted.join(timeout=5)


_CONFTEST = Path(__file__).with_name("conftest.py")


def test_a_swallowed_refusal_still_fails_the_test(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(_CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(
        """
        import socket

        def test_swallows():
            try:
                socket.getaddrinfo("api.example.invalid", 443)
            except RuntimeError:
                pass
        """
    )
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*refused DNS lookup of 'api.example.invalid'*"])


@pytest.mark.parametrize(
    ("scope", "phase"),
    [
        ("function", "setup"),
        ("function", "teardown"),
        ("module", "setup"),
        ("module", "teardown"),
    ],
)
def test_a_refusal_swallowed_in_another_fixture_still_fails(
    pytester: pytest.Pytester, scope: str, phase: str
) -> None:
    """A fixture that sets up before the guard's window or tears down after it is still caught."""
    pytester.makeconftest(_CONFTEST.read_text(encoding="utf-8"))
    swallow = (
        "    try:\n"
        '        socket.getaddrinfo("api.example.invalid", 443)\n'
        "    except RuntimeError:\n"
        "        pass\n"
    )
    before, after = (swallow, "") if phase == "setup" else ("", swallow)
    pytester.makepyfile(
        "import socket\n"
        "import pytest\n\n"
        f'@pytest.fixture(scope="{scope}", autouse=True)\n'
        "def _quiet():\n"
        f"{before}"
        "    yield\n"
        f"{after}\n"
        "def test_body():\n"
        "    pass\n"
    )
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*refused DNS lookup of 'api.example.invalid'*"])


def test_allow_network_requires_a_reason(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(_CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.allow_network
        def test_no_reason():
            pass

        @pytest.mark.allow_network(reason="exercises a real resolver")
        def test_with_reason():
            pass
        """
    )
    result = pytester.runpytest(
        "-p", "no:cacheprovider", "-W", "ignore::pytest.PytestUnknownMarkWarning"
    )
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*allow_network needs reason=*"])


# A non-loopback address the guard must refuse. AI_NUMERICHOST makes the real
# resolver parse it without a DNS query, so even a broken guard sends nothing.
_LOOKUP = """
def _lookup():
    try:
        socket.getaddrinfo("192.0.2.1", 443, flags=socket.AI_NUMERICHOST)
    except RuntimeError as exc:
        guarded = "must not reach the network" in str(exc)
        print("LOOKUP-REFUSED" if guarded else "LOOKUP-ALLOWED", flush=True)
    except Exception:
        print("LOOKUP-ALLOWED", flush=True)
    else:
        print("LOOKUP-ALLOWED", flush=True)
"""


def _run_isolated(pytester: pytest.Pytester, source: str) -> pytest.RunResult:
    """Run *source* under a copy of the unit conftest in a fresh interpreter.

    In-process, this session's own guard would sit underneath the copy and
    refuse the lookup itself, so a copy whose guard was lifted would still
    look as if it held.
    """
    pytester.makeconftest(_CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(source)
    return pytester.runpytest_subprocess(
        "-s", "-p", "no:cacheprovider", "-W", "ignore::pytest.PytestUnknownMarkWarning"
    )


def _assert_refused(result: pytest.RunResult) -> None:
    result.stdout.fnmatch_lines(["*LOOKUP-REFUSED*"])
    result.stdout.no_fnmatch_line("*LOOKUP-ALLOWED*")


def test_a_rejected_allow_network_marker_never_lifts_the_guard(pytester: pytest.Pytester) -> None:
    """A module fixture that tears down on a test whose marker was rejected stays guarded.

    The fixture sets up on the first test, before the marked test's reason is
    checked, and tears down on the marked test after that check fails.
    """
    result = _run_isolated(
        pytester,
        "import socket\nimport pytest\n"
        f"{_LOOKUP}\n"
        '@pytest.fixture(scope="module", autouse=True)\n'
        "def shared():\n"
        "    yield\n"
        "    _lookup()\n\n"
        "def test_first():\n"
        "    pass\n\n"
        "@pytest.mark.allow_network\n"
        "def test_no_reason():\n"
        "    pass\n",
    )
    result.stdout.fnmatch_lines(["*allow_network needs reason=*"])
    _assert_refused(result)


@pytest.mark.parametrize("phase", ["setup", "teardown"])
def test_a_marked_test_does_not_lift_the_guard_for_broader_fixtures(
    pytester: pytest.Pytester, phase: str
) -> None:
    """A module fixture that sets up or tears down on a marked test is still refused."""
    before, after = ("    _lookup()\n", "") if phase == "setup" else ("", "    _lookup()\n")
    result = _run_isolated(
        pytester,
        "import socket\nimport pytest\n"
        f"{_LOOKUP}\n"
        '@pytest.fixture(scope="module")\n'
        "def shared():\n"
        f"{before}"
        "    yield\n"
        f"{after}\n"
        '@pytest.mark.allow_network(reason="exercises the allow window")\n'
        "def test_marked(shared):\n"
        "    pass\n",
    )
    _assert_refused(result)
