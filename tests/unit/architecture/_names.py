"""Which function a piece of code refers to, whatever name it was imported under.

The checks that ban a call, such as ``msgspec.json.encode`` or ``time.sleep``, share this
so that ``import msgspec.json as mj`` and ``from time import sleep`` don't get past them.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tests.unit.architecture._import_scan import resolve_from


@dataclass(frozen=True)
class SourceFile:
    """One module of ``pinecone/``. *path* is relative to the repository."""

    path: str
    module: str
    is_package: bool
    text: str


def source_files(root: Path) -> Iterator[SourceFile]:
    """Every Python file under ``root/pinecone``."""
    for path in sorted((root / "pinecone").rglob("*.py")):
        rel = path.relative_to(root)
        is_package = path.stem == "__init__"
        module = ".".join((rel.parent if is_package else rel.with_suffix("")).parts)
        yield SourceFile(rel.as_posix(), module, is_package, path.read_text(encoding="utf-8"))


def imported_names(tree: ast.Module, module: str, is_package: bool) -> dict[str, set[str]]:
    """Each name an import in *tree* binds, mapped to every full dotted name it can mean."""
    names: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                full = alias.name if alias.asname else root
                names.setdefault(alias.asname or root, set()).add(full)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_from(module, is_package, node)
            for alias in node.names:
                names.setdefault(alias.asname or alias.name, set()).add(f"{base}.{alias.name}")
    return names


def dotted_names(node: ast.AST, names: dict[str, set[str]]) -> set[str]:
    """Every full name *node* can refer to. Empty if it does not start at an import."""
    if isinstance(node, ast.Name):
        return names.get(node.id, set())
    if isinstance(node, ast.Attribute):
        return {f"{owner}.{node.attr}" for owner in dotted_names(node.value, names)}
    return set()


def walk_with_owner(tree: ast.AST, owner: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Every node below *tree*, with the ``Class.method`` that holds it (``""`` at the top)."""
    for node in ast.iter_child_nodes(tree):
        yield owner, node
        inner = owner
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            inner = f"{owner}.{node.name}".lstrip(".")
        yield from walk_with_owner(node, inner)


def uses_of(wanted: frozenset[str], source: SourceFile) -> Iterator[tuple[str, int, str]]:
    """``(owner, line, full name)`` for each place *source* refers to a name in *wanted*."""
    tree = ast.parse(source.text)
    names = imported_names(tree, source.module, source.is_package)
    for owner, node in walk_with_owner(tree):
        if isinstance(node, ast.Name | ast.Attribute):
            for full in sorted(dotted_names(node, names) & wanted):
                yield owner, node.lineno, full


def calls_to(wanted: frozenset[str], source: SourceFile) -> Iterator[tuple[str, ast.Call, str]]:
    """``(owner, call, full name)`` for each call in *source* to a name in *wanted*."""
    tree = ast.parse(source.text)
    names = imported_names(tree, source.module, source.is_package)
    for owner, node in walk_with_owner(tree):
        if isinstance(node, ast.Call):
            for full in sorted(dotted_names(node.func, names) & wanted):
                yield owner, node, full
