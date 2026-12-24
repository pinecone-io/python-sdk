"""No path under ``pinecone/`` interpolates a value without percent-encoding it.

An AST scan of the package, derived at run time, that fails when an unencoded
path-parameter site appears anywhere. An unencoded ``/`` in a caller's value
addresses a different endpoint: ``describe(name="x/backups")`` listed backups
instead of describing an index. The HTTP boundary cannot repair that, because by
then it cannot tell a caller's ``/`` from a structural one.

The tests that send requests and assert on the request line are in
``tests/unit/test_path_param_encoding_417.py``.
"""

from __future__ import annotations

import ast
import pathlib
import re
from collections import Counter

import pytest

from tests.unit.architecture._rules import RULES, enforce

RULE = RULES["13"]

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[3] / "pinecone"

_ENCODE = "encode the value with quote(value, safe=''), the way pinecone/client/backups.py does"
_ENCODER_NAMES = frozenset({"quote", "_encode_document_namespace"})

Site = tuple[str, str, str]
"""``(module path, path template with one ``{}`` per interpolation, value expression)``."""


def _called_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return getattr(func, "id", None)


def _names_bound_to_an_encoder(tree: ast.Module) -> set[str]:
    """Locals holding an already-encoded segment, e.g. ``segment = quote(ns, safe="")``."""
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


def _raw_interpolations(source: str) -> list[tuple[int, str, str]]:
    """``(line, path template, value expression)`` of each unencoded interpolation.

    A path-shaped f-string is one whose first literal chunk starts with ``/``.
    """
    tree = ast.parse(source)
    encoder_locals = _names_bound_to_an_encoder(tree)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        first = node.values[0]
        if not (isinstance(first, ast.Constant) and str(first.value).startswith("/")):
            continue
        for part in node.values:
            if isinstance(part, ast.FormattedValue) and not _is_encoded(part.value, encoder_locals):
                found.append((node.lineno, _template(node), ast.unparse(part.value)))
    return found


def raw_path_param_sites(source: str, module: str) -> Counter[Site]:
    """Every interpolation into a path-shaped f-string that is not encoded.

    Counted rather than collected into a set, so a second site carrying a
    template already on the books is still a new site.
    """
    return Counter((module, template, value) for _, template, value in _raw_interpolations(source))


def scan_package() -> list[str]:
    """One ``path:line  problem`` entry per unencoded site in the package."""
    return [
        f"{path.relative_to(PACKAGE_ROOT.parent).as_posix()}:{line}  {template} takes {value} "
        "without encoding it"
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
        for line, template, value in _raw_interpolations(path.read_text())
    ]


CONVERTED_MODULES = (
    "pinecone/_client.py",
    "pinecone/_internal/imports_helpers.py",
    "pinecone/admin/api_keys.py",
    "pinecone/admin/invites.py",
    "pinecone/admin/organizations.py",
    "pinecone/admin/projects.py",
    "pinecone/admin/role_bindings.py",
    "pinecone/admin/service_accounts.py",
    "pinecone/admin/users.py",
    "pinecone/async_client/assistants.py",
    "pinecone/async_client/backup_schedules.py",
    "pinecone/async_client/backups.py",
    "pinecone/async_client/collections.py",
    "pinecone/async_client/indexes.py",
    "pinecone/async_client/pinecone.py",
    "pinecone/async_client/restore_jobs.py",
    "pinecone/client/assistants.py",
    "pinecone/client/backup_schedules.py",
    "pinecone/client/backups.py",
    "pinecone/client/collections.py",
    "pinecone/client/indexes.py",
    "pinecone/client/restore_jobs.py",
)


def test_no_unencoded_path_param_site_anywhere() -> None:
    """A raw site anywhere in ``pinecone/`` fails here rather than shipping.

    #417 left an inventory of known-raw sites for #460 to work through. That
    inventory is empty, so the assertion is now the flat one: no exceptions.
    """
    enforce(RULE, scan_package(), change=_ENCODE)


@pytest.mark.parametrize("module", CONVERTED_MODULES)
def test_converted_module_has_no_unencoded_site_left(module: str) -> None:
    enforce(
        RULE, [site for site in scan_package() if site.startswith(f"{module}:")], change=_ENCODE
    )


_RAW = 'def f(self, name):\n    self._http.get(f"/indexes/{name}")\n'
_ENCODED = "def f(self, name):\n    self._http.get(f\"/indexes/{quote(name, safe='')}\")\n"
_ENCODED_LOCAL = (
    "def f(self, ns):\n    seg = _encode_document_namespace(ns)\n"
    '    self._http.get(f"/namespaces/{seg}/documents/fetch")\n'
)
_NOT_A_PATH = 'def f(self, name):\n    logger.info(f"index {name} described")\n'
_TWO_RAW_ONE_TEMPLATE = 'def f(self, a, b):\n    self._http.get(f"/files/{a}/{b}")\n'


def test_scanner_flags_the_pre_fix_shape() -> None:
    assert raw_path_param_sites(_RAW, "m.py") == Counter({("m.py", "/indexes/{}", "name"): 1})


def test_scanner_accepts_a_quoted_site() -> None:
    assert raw_path_param_sites(_ENCODED, "m.py") == Counter()


def test_scanner_accepts_a_segment_encoded_into_a_local() -> None:
    assert raw_path_param_sites(_ENCODED_LOCAL, "m.py") == Counter()


def test_scanner_ignores_an_f_string_that_is_not_a_path() -> None:
    assert raw_path_param_sites(_NOT_A_PATH, "m.py") == Counter()


def test_scanner_counts_each_interpolation_separately() -> None:
    """Two parameters in one template are two sites, so fixing one is still a failure."""
    assert raw_path_param_sites(_TWO_RAW_ONE_TEMPLATE, "m.py") == Counter(
        {("m.py", "/files/{}/{}", "a"): 1, ("m.py", "/files/{}/{}", "b"): 1}
    )


@pytest.mark.parametrize("module", CONVERTED_MODULES)
def test_scanner_would_still_catch_a_regression_in_a_converted_module(module: str) -> None:
    """Run the scanner over real source with the fix textually undone.

    The obvious control -- assert the scanner finds *something* in the tree --
    would pass today only because sites remain deferred, and would start failing
    the moment the last one is encoded. So the non-vacuity check reverts the
    encoding in real module source instead: it proves the scanner matches this
    codebase's actual shapes, and it keeps proving it after the tree is clean.
    """
    source = (PACKAGE_ROOT.parent / module).read_text()
    reverted = re.sub(r"quote\((.+?), safe=''\)", r"\1", source)
    assert reverted != source, f"{module} has no encoded site to revert"
    assert raw_path_param_sites(reverted, module), (
        f"the scanner missed every un-encoded site in {module}"
    )
