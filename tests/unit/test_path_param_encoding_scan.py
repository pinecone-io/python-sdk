"""No request path under ``pinecone/`` interpolates a value without encoding it."""

from __future__ import annotations

import ast
import pathlib
import re
from collections import Counter

import pytest

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "pinecone"

_ENCODER_NAMES = frozenset({"encode_path_param"})

Site = tuple[str, str, str]
"""``(module path, path template with one ``{}`` per interpolation, value expression)``."""


def _called_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return getattr(func, "id", None)


def _names_bound_to_an_encoder(tree: ast.Module) -> set[str]:
    """Locals holding an encoded segment, e.g. ``segment = encode_path_param(ns)``."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _called_name(node.value) in _ENCODER_NAMES
        ):
            bound.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return bound


def _is_encoded(expr: ast.expr, encoder_locals: set[str]) -> bool:
    if isinstance(expr, ast.Call):
        return _called_name(expr) in _ENCODER_NAMES
    return isinstance(expr, ast.Name) and expr.id in encoder_locals


def _template(node: ast.JoinedStr) -> str:
    return "".join(
        str(part.value) if isinstance(part, ast.Constant) else "{}" for part in node.values
    )


def raw_path_param_sites(source: str, module: str) -> Counter[Site]:
    """Every interpolation into a path-shaped f-string that is not encoded.

    A path-shaped f-string is one whose first literal chunk starts with ``/``.
    """
    tree = ast.parse(source)
    encoder_locals = _names_bound_to_an_encoder(tree)
    found: Counter[Site] = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        first = node.values[0]
        if not (isinstance(first, ast.Constant) and str(first.value).startswith("/")):
            continue
        for part in node.values:
            if isinstance(part, ast.FormattedValue) and not _is_encoded(part.value, encoder_locals):
                found[(module, _template(node), ast.unparse(part.value))] += 1
    return found


def scan_package() -> Counter[Site]:
    found: Counter[Site] = Counter()
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        module = path.relative_to(PACKAGE_ROOT.parent).as_posix()
        found += raw_path_param_sites(path.read_text(encoding="utf-8"), module)
    return found


MODULES_WITH_PATH_PARAMS = (
    "pinecone/_client.py",
    "pinecone/admin/api_keys.py",
    "pinecone/admin/organizations.py",
    "pinecone/admin/projects.py",
    "pinecone/async_client/assistants.py",
    "pinecone/async_client/async_index.py",
    "pinecone/async_client/backups.py",
    "pinecone/async_client/collections.py",
    "pinecone/async_client/indexes.py",
    "pinecone/async_client/inference.py",
    "pinecone/async_client/pinecone.py",
    "pinecone/async_client/restore_jobs.py",
    "pinecone/client/assistants.py",
    "pinecone/client/backups.py",
    "pinecone/client/collections.py",
    "pinecone/client/indexes.py",
    "pinecone/client/inference.py",
    "pinecone/client/restore_jobs.py",
    "pinecone/grpc/__init__.py",
    "pinecone/index/__init__.py",
    "pinecone/preview/async_documents.py",
    "pinecone/preview/async_indexes.py",
    "pinecone/preview/documents.py",
    "pinecone/preview/indexes.py",
)


def test_no_unencoded_path_param_site_anywhere() -> None:
    found = scan_package()
    assert not found, (
        f"unencoded path-parameter site(s); wrap the value in encode_path_param(): {sorted(found)}"
    )


_RAW = 'def f(self, name):\n    self._http.get(f"/indexes/{name}")\n'
_ENCODED = 'def f(self, name):\n    self._http.get(f"/indexes/{encode_path_param(name)}")\n'
_QUOTED = "def f(self, name):\n    self._http.get(f\"/indexes/{quote(name, safe='')}\")\n"
_ENCODED_LOCAL = (
    "def f(self, ns):\n    seg = encode_path_param(ns)\n"
    '    self._http.get(f"/namespaces/{seg}/documents/fetch")\n'
)
_NOT_A_PATH = 'def f(self, name):\n    logger.info(f"index {name} described")\n'
_TWO_RAW_ONE_TEMPLATE = 'def f(self, a, b):\n    self._http.get(f"/files/{a}/{b}")\n'


def test_scanner_flags_an_unencoded_site() -> None:
    assert raw_path_param_sites(_RAW, "m.py") == Counter({("m.py", "/indexes/{}", "name"): 1})


def test_scanner_flags_a_site_encoded_by_another_function() -> None:
    assert raw_path_param_sites(_QUOTED, "m.py") == Counter(
        {("m.py", "/indexes/{}", "quote(name, safe='')"): 1}
    )


@pytest.mark.parametrize("source", [_ENCODED, _ENCODED_LOCAL, _NOT_A_PATH])
def test_scanner_accepts(source: str) -> None:
    assert raw_path_param_sites(source, "m.py") == Counter()


def test_scanner_counts_each_interpolation_separately() -> None:
    assert raw_path_param_sites(_TWO_RAW_ONE_TEMPLATE, "m.py") == Counter(
        {("m.py", "/files/{}/{}", "a"): 1, ("m.py", "/files/{}/{}", "b"): 1}
    )


@pytest.mark.parametrize("module", MODULES_WITH_PATH_PARAMS)
def test_scanner_matches_the_shapes_in_each_module(module: str) -> None:
    """Undo the encoding in the real source and expect the scanner to notice.

    A clean tree gives the scanner nothing to find, so without this it could
    stop matching the package's own shapes and still pass.
    """
    source = (PACKAGE_ROOT.parent / module).read_text(encoding="utf-8")
    reverted, count = re.subn(r"encode_path_param\((\w+)\)", r"\1", source)
    assert count, f"{module} has no encoded site to revert"
    assert sum(raw_path_param_sites(reverted, module).values()) == count
