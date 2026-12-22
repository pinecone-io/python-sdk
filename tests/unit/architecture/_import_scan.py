"""AST helpers shared by the import-structure checks in this directory.

``test_declared_dependencies.py`` asks which third-party modules a file loads
eagerly; ``test_import_layers.py`` asks which ``pinecone`` modules each file
imports and when. Both need the same two judgments about a statement: is it
behind ``if TYPE_CHECKING:``, and does a ``try`` around it absorb
``ImportError``. They live here so the two checks cannot disagree.

The lists of client modules and resource packages are here for the same reason:
the layer, budget and client-shape checks all read them.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Literal

ImportKind = Literal["module", "typing", "local"]


def is_type_checking_guard(test: ast.expr) -> bool:
    """Whether an ``if`` test is ``TYPE_CHECKING`` or ``typing.TYPE_CHECKING``."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def catches_import_error(handlers: list[ast.ExceptHandler]) -> bool:
    """Whether any handler of a ``try`` would absorb an ``ImportError``."""
    caught = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
    for handler in handlers:
        node = handler.type
        if node is None:
            return True
        candidates: list[ast.expr] = list(node.elts) if isinstance(node, ast.Tuple) else [node]
        for candidate in candidates:
            if isinstance(candidate, ast.Name) and candidate.id in caught:
                return True
            if isinstance(candidate, ast.Attribute) and candidate.attr in caught:
                return True
    return False


@dataclass(frozen=True)
class ImportSite:
    """One module an import statement names.

    ``kind`` says when the import runs: ``module`` when the importing module
    loads (including class bodies and ``try`` blocks), ``local`` only when a
    function is called, and ``typing`` never (``if TYPE_CHECKING:``).
    """

    target: str
    kind: ImportKind
    lineno: int
    last_lineno: int = 0


def resolve_from(module: str, is_package: bool, node: ast.ImportFrom) -> str:
    """Absolute module name of a possibly relative ``from ... import``."""
    if node.level == 0:
        return node.module or ""
    base = module.split(".")
    if not is_package:
        base = base[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def iter_import_sites(
    tree: ast.Module,
    module: str,
    is_package: bool,
    known_modules: frozenset[str] = frozenset(),
) -> list[ImportSite]:
    """Every module named by an import in *tree*, classified by when it runs.

    ``from a.b import c`` names the submodule ``a.b.c`` when *known_modules*
    contains it, and nothing else: a sibling import such as ``from . import
    async_index`` is about ``async_index``, not about its package. When ``c``
    is not a known module (an attribute, or a compiled extension) it yields both
    ``a.b`` and ``a.b.c``, so a contract that matches by prefix sees either.
    """
    sites: list[ImportSite] = []

    def visit(stmt: ast.stmt, kind: ImportKind) -> None:
        if isinstance(stmt, ast.Import):
            sites.extend(
                ImportSite(a.name, kind, stmt.lineno, stmt.end_lineno or 0) for a in stmt.names
            )
            return
        if isinstance(stmt, ast.ImportFrom):
            base = resolve_from(module, is_package, stmt)
            names_base = False
            for alias in stmt.names:
                if alias.name == "*":
                    names_base = True
                    continue
                full = f"{base}.{alias.name}" if base else alias.name
                sites.append(ImportSite(full, kind, stmt.lineno, stmt.end_lineno or 0))
                if full not in known_modules:
                    names_base = True
            if names_base and base:
                sites.append(ImportSite(base, kind, stmt.lineno, stmt.end_lineno or 0))
            return
        if isinstance(stmt, ast.If) and is_type_checking_guard(stmt.test):
            for child in stmt.body:
                visit(child, "typing")
            for child in stmt.orelse:
                visit(child, kind)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and kind == "module":
            kind = "local"
        for node in ast.iter_child_nodes(stmt):
            if isinstance(node, ast.stmt):
                visit(node, kind)
            elif isinstance(node, (ast.ExceptHandler, ast.match_case)):
                for grandchild in node.body:
                    visit(grandchild, kind)

    for stmt in tree.body:
        visit(stmt, "module")
    return sites


CLIENT_MODULES = frozenset(
    {
        "pinecone._client",
        "pinecone.index",
        "pinecone.async_client.pinecone",
        "pinecone.async_client.async_index",
        "pinecone.admin.admin",
        "pinecone.grpc",
        "pinecone.grpc.pinecone_grpc",
    }
)
"""The modules that define a client. Each may load a resource only inside a function."""

RESOURCE_PACKAGES = (
    "pinecone.client",
    "pinecone.async_client",
    "pinecone.admin",
    "pinecone.grpc",
)
_GRPC_SUPPORT = frozenset({"pinecone.grpc._protocol", "pinecone.grpc.future"})


def is_resource_module(name: str) -> bool:
    """Whether *name* is a module that defines resource classes, or a name inside one.

    Every module in a resource package counts unless it defines a client or is gRPC
    support code, so a new resource needs no entry.
    """
    module = ".".join(name.split(".")[:3])
    return (
        module.startswith(tuple(f"{package}." for package in RESOURCE_PACKAGES))
        and module not in CLIENT_MODULES
        and module not in _GRPC_SUPPORT
    )
