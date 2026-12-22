"""URL schemes come from ``normalize_host``; Pinecone hostnames from ``constants.py``.

Two rules over the AST of ``pinecone/``:

* ``url-scheme``: no code adds an ``http://`` or ``https://`` scheme by hand
  (``f"https://{host}"``, ``"https://" + host``, ``"https://%s" % host``,
  ``"https://{}".format(host)``) outside ``normalize_host`` in
  ``pinecone/_internal/config.py``. Prepending by hand is how a host that
  already carries a scheme turns into ``https://https://...``.
* ``pinecone-host``: no string literal names a ``*.pinecone.io`` host outside
  ``pinecone/_internal/constants.py``. A hard-coded service host is what lets
  a test aimed at a simulator or a private deployment reach production
  instead; keeping every one in a single file keeps them overridable and easy
  to audit. Docstrings, and links to the documentation hosts in
  ``DOCUMENTATION_HOSTS``, are exempt.

A line that must break a rule carries a marker::

    url = f"https://{x}"  # sdk-lint: allow url-scheme - <reason>

The reason is required, and a marker that excuses nothing fails.

This replaces ``scripts/check_scheme_prepend.sh``, which no workflow ran and
which only matched the literal text ``f"https://{``.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.unit.architecture._rules import RULES, enforce

RULE = RULES["13"]

REPO_ROOT = Path(__file__).resolve().parents[3]

SCHEME_OWNER = ("pinecone/_internal/config.py", "normalize_host")
HOST_OWNER = "pinecone/_internal/constants.py"
DOCUMENTATION_HOSTS = frozenset({"docs.pinecone.io", "sdk.pinecone.io"})

_SCHEME = re.compile(r"^https?://", re.IGNORECASE)
_PINECONE_HOST = re.compile(r"(?<![\w-])((?:[a-z0-9-]*\.)+pinecone\.io)(?![\w-])", re.IGNORECASE)
_MARKER = re.compile(
    r"#\s*sdk-lint:\s*allow\s+(?P<rule>url-scheme|pinecone-host)\b\s*(?:-\s*(?P<reason>.*))?$"
)

_INSTEAD = {
    "url-scheme": "pass the host through normalize_host() from pinecone/_internal/config.py, "
    "which adds https:// only when no scheme is present, the way "
    "pinecone/models/indexes/index.py does",
    "pinecone-host": "define the URL as a constant in pinecone/_internal/constants.py and "
    "import it from there, the way pinecone/_client.py imports DEFAULT_BASE_URL",
}


@dataclass(frozen=True)
class Finding:
    path: str
    lineno: int
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.path}:{self.lineno}  [{self.rule}] {self.detail}"


def _is_scheme_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and bool(_SCHEME.match(node.value))
    )


def _prepends_scheme(node: ast.expr) -> bool:
    """Whether *node* builds a string that starts with a literal scheme plus data."""
    if isinstance(node, ast.JoinedStr):
        if not any(isinstance(v, ast.FormattedValue) for v in node.values):
            return False
        first = node.values[0]
        if _is_scheme_literal(first):
            return True
        return isinstance(first, ast.FormattedValue) and any(
            _is_scheme_literal(n) for n in ast.walk(first.value)
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return _is_scheme_literal(node.left)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        return _is_scheme_literal(node.func.value)
    return False


def _statement_strings(tree: ast.Module) -> set[int]:
    """ids of string constants that are whole expression statements (docstrings)."""
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }


def _owner_ranges(tree: ast.Module, function: str) -> list[range]:
    return [
        range(node.lineno, (node.end_lineno or node.lineno) + 1)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function
    ]


def _markers(source: str) -> dict[tuple[int, str], str]:
    found: dict[tuple[int, str], str] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            match = _MARKER.search(token.string)
            if match:
                found[(token.start[0], match.group("rule"))] = (match.group("reason") or "").strip()
    return found


def scan_file(rel: str, source: str) -> list[Finding]:
    """Findings for one file, before markers are applied."""
    tree = ast.parse(source, filename=rel)
    findings: list[Finding] = []

    owned: list[range] = []
    if rel == SCHEME_OWNER[0]:
        owned = _owner_ranges(tree, SCHEME_OWNER[1])
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.expr)
            and _prepends_scheme(node)
            and not any(node.lineno in r for r in owned)
        ):
            findings.append(
                Finding(
                    rel, node.lineno, "url-scheme", f"builds a URL by hand: {ast.unparse(node)}"
                )
            )

    if rel != HOST_OWNER:
        docstrings = _statement_strings(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
            ):
                for host in _PINECONE_HOST.findall(node.value):
                    if host.lower() not in DOCUMENTATION_HOSTS:
                        findings.append(
                            Finding(
                                rel, node.lineno, "pinecone-host", f"hard-codes the host {host}"
                            )
                        )
    return findings


def _python_files(root: Path) -> list[Path]:
    return sorted((root / "pinecone").rglob("*.py"))


def check_tree(root: Path) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    marker_problems: list[str] = []
    for path in _python_files(root):
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        markers = _markers(source)
        used: set[tuple[int, str]] = set()
        for finding in scan_file(rel, source):
            key = (finding.lineno, finding.rule)
            if key in markers:
                used.add(key)
            else:
                findings.append(finding)
        for (lineno, rule), reason in sorted(markers.items()):
            if not reason:
                marker_problems.append(
                    f"{rel}:{lineno}  the {rule} marker needs a reason: "
                    f"`# sdk-lint: allow {rule} - <why>`"
                )
            elif (lineno, rule) not in used:
                marker_problems.append(f"{rel}:{lineno}  this {rule} marker excuses nothing")
    return findings, marker_problems


def test_no_hand_built_schemes_or_hard_coded_pinecone_hosts() -> None:
    findings, marker_problems = check_tree(REPO_ROOT)
    enforce(
        RULE,
        [str(f) for f in findings],
        change="; ".join(dict.fromkeys(_INSTEAD[f.rule] for f in findings)),
        exemption="append `# sdk-lint: allow <url-scheme or pinecone-host> - <reason>` to the line",
        stale=marker_problems,
    )


def test_scan_is_not_vacuous() -> None:
    """Guard against a scan that walks no files and passes vacuously."""
    files = _python_files(REPO_ROOT)
    assert len(files) > 100
    strings = sum(
        isinstance(node, ast.Constant) and isinstance(node.value, str)
        for path in files
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
    )
    assert strings > 0


def _write(root: Path, rel: str, source: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("from __future__ import annotations\n" + source, encoding="utf-8")


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ('def f(host):\n    return f"https://{host}"\n', "url-scheme"),
        ('def f(host):\n    return f"http://{host}:5081"\n', "url-scheme"),
        ('def f(host):\n    return "https://" + host\n', "url-scheme"),
        ('def f(host):\n    return "https://%s" % host\n', "url-scheme"),
        ('def f(host):\n    return "https://{}".format(host)\n', "url-scheme"),
        ("def f(scheme, host):\n    return f\"{scheme or 'https://'}{host}\"\n", "url-scheme"),
        ('URL = "https://login.pinecone.io/oauth/token"\n', "pinecone-host"),
        ('def f(env):\n    return f"https://{env}.svc.pinecone.io"\n', "url-scheme"),
        ('def f(env):\n    return f"{env}.svc.pinecone.io"\n', "pinecone-host"),
        ('def f(x):\n    return "{}.pinecone.io".format(x)\n', "pinecone-host"),
        ('HOST = "API.PINECONE.IO"\n', "pinecone-host"),
    ],
)
def test_check_catches_a_deliberate_violation(tmp_path: Path, source: str, rule: str) -> None:
    _write(tmp_path, "pinecone/thing.py", source)
    findings, _ = check_tree(tmp_path)
    assert rule in {f.rule for f in findings}


@pytest.mark.parametrize(
    "source",
    [
        'def f():\n    """Connects to https://api.pinecone.io by default."""\n',
        'MSG = "see https://docs.pinecone.io/guides and https://sdk.pinecone.io/python"\n',
        'def f(host):\n    return host.startswith(("https://", "http://"))\n',
        'def f(host):\n    return host.removeprefix("https://")\n',
        'def f(host):\n    return f"{host}/indexes"\n',
        'NAME = "notpinecone.io"\n',
    ],
)
def test_check_allows_the_permitted_shapes(tmp_path: Path, source: str) -> None:
    _write(tmp_path, "pinecone/thing.py", source)
    assert check_tree(tmp_path) == ([], [])


def test_owners_are_exempt(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pinecone/_internal/config.py",
        'def normalize_host(host):\n    return f"https://{host}"\n',
    )
    _write(tmp_path, "pinecone/_internal/constants.py", 'URL = "https://api.pinecone.io"\n')
    assert check_tree(tmp_path) == ([], [])


def test_marker_with_a_reason_excuses_the_line(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pinecone/thing.py",
        'URL = "https://x.pinecone.io"  # sdk-lint: allow pinecone-host - fixture host\n',
    )
    assert check_tree(tmp_path) == ([], [])


def test_marker_without_a_reason_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pinecone/thing.py",
        'URL = "https://x.pinecone.io"  # sdk-lint: allow pinecone-host\n',
    )
    findings, problems = check_tree(tmp_path)
    assert findings == []
    assert len(problems) == 1 and "needs a reason" in problems[0]


def test_marker_that_excuses_nothing_fails(tmp_path: Path) -> None:
    _write(tmp_path, "pinecone/thing.py", "X = 1  # sdk-lint: allow url-scheme - stale\n")
    findings, problems = check_tree(tmp_path)
    assert findings == []
    assert len(problems) == 1 and "excuses nothing" in problems[0]
