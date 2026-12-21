"""Import-layer contracts that hold today, pinned so they keep holding.

The package is layered: clients on top, resource namespaces under them,
``_internal`` helpers below those, and ``pinecone.errors`` at the bottom. The
layering is what keeps ``import pinecone`` cheap and keeps import cycles out,
and nothing enforced it until this file. Each contract below names packages,
not heuristics:

* C1 ``pinecone.errors`` imports nothing else from ``pinecone``, so any module
  can import the exception hierarchy without a cycle.
* C3 ``pinecone._internal`` never imports a client, a resource namespace or
  ``pinecone.admin`` at runtime (``TYPE_CHECKING`` imports are fine).
* C5 only ``pinecone/grpc/**`` imports the Rust extension ``pinecone._grpc``.
* C7 client modules import resource modules only lazily, inside a function or
  under ``TYPE_CHECKING``. This is what makes ``from pinecone import
  Pinecone`` load a couple of dozen modules instead of a hundred.
* C8 sync and async code never import each other. They share ``_internal`` and
  ``models``.

An import that must break a contract carries a marker on one of its lines::

    from pinecone.index import Index  # sdk-lint: allow import-layer - <reason>

The reason is required. A marker on a line that breaks no contract fails too,
so stale markers do not pile up.

The scan is over the AST (see ``_import_scan.py``), never the file text.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import Finding, how_to_mark, without_marked
from tests.unit.architecture._import_scan import (
    CLIENT_MODULES,
    RESOURCE_PACKAGES,
    ImportKind,
    is_resource_module,
    iter_import_sites,
)
from tests.unit.architecture._rules import RULES, Rule, enforce

RULE = RULES["4"]
LAZY_RULE = RULES["2"]

REPO_ROOT = Path(__file__).resolve().parents[3]

CLIENTS = (
    "pinecone._client",
    "pinecone.index",
    "pinecone.async_client.pinecone",
    "pinecone.async_client.async_index",
    "pinecone.grpc",
)
RESOURCES = ("pinecone.client", "pinecone.async_client")
SYNC = ("pinecone._client", "pinecone.client", "pinecone.index", "pinecone.grpc")
ASYNC = ("pinecone.async_client",)


def _under(name: str, *prefixes: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


@dataclass(frozen=True)
class Contract:
    key: str
    summary: str
    instead: str
    breaks: Callable[[str, str, ImportKind], bool]
    rule: Rule = RULE


CONTRACTS = (
    Contract(
        "C1",
        "pinecone.errors imports nothing else from pinecone",
        "keep the exception module a leaf: move the helper it needs into "
        "pinecone/errors/, the way _detail_str sits in pinecone/errors/exceptions.py, or pass the "
        "value in from the caller",
        lambda src, dst, kind: (
            _under(src, "pinecone.errors")
            and _under(dst, "pinecone")
            and not _under(dst, "pinecone.errors")
        ),
    ),
    Contract(
        "C3",
        "pinecone._internal never imports clients, resources or admin at runtime",
        "pass what the helper needs in as an argument, the way poll_index_until_ready takes "
        "describe_fn, or import it under `if TYPE_CHECKING:` if it is only an annotation",
        lambda src, dst, kind: (
            kind != "typing"
            and _under(src, "pinecone._internal")
            and _under(dst, *CLIENTS, *RESOURCES, "pinecone.admin")
        ),
    ),
    Contract(
        "C5",
        "only pinecone/grpc/** imports the Rust extension pinecone._grpc",
        "go through pinecone.grpc, which loads the extension on first use, the way "
        "Pinecone.index does",
        lambda src, dst, kind: _under(dst, "pinecone._grpc") and not _under(src, "pinecone.grpc"),
    ),
    Contract(
        "C7",
        "clients and package __init__ files import resource modules only lazily",
        "move the import into the property or method that builds the resource, the way "
        "Pinecone.backups does, or under `if TYPE_CHECKING:` if it is only an annotation",
        lambda src, dst, kind: (
            kind == "module"
            and src in {"pinecone", *CLIENT_MODULES, *RESOURCE_PACKAGES}
            and is_resource_module(dst)
        ),
        LAZY_RULE,
    ),
    Contract(
        "C8",
        "sync and async code never import each other",
        "move the shared code to pinecone/_internal or pinecone/models and import it from both "
        "sides, the way both Indexes classes use pinecone/_internal/indexes_helpers.py",
        lambda src, dst, kind: (
            kind != "typing"
            and (
                (_under(src, *ASYNC) and _under(dst, *SYNC))
                or (_under(src, *SYNC) and _under(dst, *ASYNC))
            )
        ),
    ),
)


@dataclass(frozen=True)
class Violation:
    path: str
    lineno: int
    contract: Contract
    target: str

    def __str__(self) -> str:
        return (
            f"{self.path}:{self.lineno}  imports {self.target}, which breaks "
            f"{self.contract.key}: {self.contract.summary}"
        )


def _module_name(path: Path, root: Path) -> tuple[str, bool]:
    parts = list(path.relative_to(root).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    return ".".join(parts[:-1] if is_package else parts), is_package


def _python_files(root: Path) -> list[Path]:
    return sorted((root / "pinecone").rglob("*.py"))


def check_layers(root: Path) -> tuple[list[Violation], list[str]]:
    """Contract violations under ``root/pinecone``, and problems with markers."""
    violations: list[Violation] = []
    marker_problems: list[str] = []
    files = _python_files(root)
    known = frozenset(_module_name(path, root)[0] for path in files)
    for path in files:
        rel = str(path.relative_to(root))
        source = path.read_text(encoding="utf-8")
        module, is_package = _module_name(path, root)
        broken: dict[Finding, Violation] = {}
        for site in iter_import_sites(ast.parse(source, filename=rel), module, is_package, known):
            for contract in CONTRACTS:
                if contract.breaks(module, site.target, site.kind):
                    violation = Violation(rel, site.lineno, contract, site.target)
                    broken.setdefault(
                        Finding(rel, site.lineno, contract.key, site.last_lineno), violation
                    )
        remaining, problems = without_marked("import-layer", rel, source, broken)
        violations += [broken[finding] for finding in remaining]
        marker_problems += problems
    return violations, marker_problems


@pytest.mark.parametrize("rule", [RULE, LAZY_RULE], ids=lambda rule: f"rule {rule.key}")
def test_import_layer_contracts_hold(rule: Rule) -> None:
    violations, marker_problems = check_layers(REPO_ROOT)
    broken = [v for v in violations if v.contract.rule is rule]
    enforce(
        rule,
        [str(v) for v in broken],
        change="; ".join(dict.fromkeys(v.contract.instead for v in broken)),
        exemption=how_to_mark("import-layer"),
        stale=marker_problems if rule is RULE else (),
    )


def test_scan_is_not_vacuous() -> None:
    """Guard against a scan that walks no files and passes vacuously."""
    files = _python_files(REPO_ROOT)
    assert len(files) > 100
    sites = sum(
        len(
            iter_import_sites(
                ast.parse(path.read_text(encoding="utf-8")), *_module_name(path, REPO_ROOT)
            )
        )
        for path in files
    )
    assert sites > 0


def _write(root: Path, rel: str, source: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    for parent in path.relative_to(root).parents:
        init = root / parent / "__init__.py"
        if parent != Path(".") and not init.exists():
            init.write_text("", encoding="utf-8")
    path.write_text(source, encoding="utf-8")


@pytest.mark.parametrize(
    ("rel", "source", "key"),
    [
        ("pinecone/errors/exceptions.py", "from pinecone.models import X\n", "C1"),
        ("pinecone/errors/exceptions.py", "def f():\n    from .. import _client\n", "C1"),
        ("pinecone/_internal/helper.py", "from pinecone.client.indexes import Indexes\n", "C3"),
        ("pinecone/_internal/helper.py", "def f():\n    import pinecone.admin.admin\n", "C3"),
        ("pinecone/_internal/helper.py", "from pinecone import _grpc\n", "C5"),
        ("pinecone/models/thing.py", "def f():\n    import pinecone._grpc\n", "C5"),
        ("pinecone/_client.py", "from pinecone.client.indexes import Indexes\n", "C7"),
        ("pinecone/async_client/pinecone.py", "from .indexes import AsyncIndexes\n", "C7"),
        ("pinecone/async_client/__init__.py", "from .collections import AsyncCollections\n", "C7"),
        ("pinecone/client/__init__.py", "from pinecone.client.backups import Backups\n", "C7"),
        ("pinecone/admin/admin.py", "from pinecone.admin.projects import Projects\n", "C7"),
        ("pinecone/admin/__init__.py", "from pinecone.admin import projects\n", "C7"),
        ("pinecone/grpc/__init__.py", "from .namespaces import GrpcNamespaces\n", "C7"),
        ("pinecone/grpc/pinecone_grpc.py", "from pinecone.grpc import namespaces\n", "C7"),
        ("pinecone/__init__.py", "from pinecone.client.backups import Backups\n", "C7"),
        (
            "pinecone/async_client/indexes.py",
            "from pinecone.client.indexes import Indexes\n",
            "C8",
        ),
        ("pinecone/async_client/pinecone.py", "def f():\n    from pinecone import _client\n", "C8"),
        ("pinecone/async_client/async_index.py", "from pinecone.index import Index\n", "C8"),
        ("pinecone/async_client/batch.py", "from pinecone.grpc import GrpcIndex\n", "C8"),
        (
            "pinecone/_client.py",
            "def f():\n    from pinecone.async_client.async_index import AsyncIndex\n",
            "C8",
        ),
        ("pinecone/client/indexes.py", "from ..async_client import indexes\n", "C8"),
        (
            "pinecone/index/__init__.py",
            "try:\n    from pinecone.client import documents\nexcept ImportError:\n    pass\n",
            "C7",
        ),
    ],
)
def test_check_catches_a_deliberate_violation(
    tmp_path: Path, rel: str, source: str, key: str
) -> None:
    _write(tmp_path, rel, "from __future__ import annotations\n" + source)
    violations, _ = check_layers(tmp_path)
    assert [v.contract.key for v in violations] == [key]
    assert str(violations[0]).startswith(f"{rel}:")


@pytest.mark.parametrize(
    ("rel", "source"),
    [
        ("pinecone/errors/exceptions.py", "from pinecone.errors.base import X\n"),
        (
            "pinecone/_internal/helper.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pinecone.index import Index\n",
        ),
        ("pinecone/grpc/__init__.py", "from pinecone import _grpc\n"),
        (
            "pinecone/_client.py",
            "def indexes():\n    from pinecone.client.indexes import Indexes\n",
        ),
        (
            "pinecone/async_client/pinecone.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .indexes import AsyncIndexes\n",
        ),
        ("pinecone/async_client/indexes.py", "from pinecone.async_client.helpers import x\n"),
        ("pinecone/async_client/indexes.py", "from pinecone._internal.batch import x\n"),
        (
            "pinecone/async_client/indexes.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pinecone.client.indexes import Indexes\n",
        ),
    ],
)
def test_check_allows_the_permitted_shapes(tmp_path: Path, rel: str, source: str) -> None:
    _write(tmp_path, rel, "from __future__ import annotations\n" + source)
    assert check_layers(tmp_path) == ([], [])


@pytest.mark.parametrize(
    ("rel", "source"),
    [
        ("pinecone/async_client/pinecone.py", "from . import async_index\n"),
        ("pinecone/async_client/async_index.py", "from pinecone.async_client import pinecone\n"),
    ],
)
def test_sibling_client_import_is_not_read_as_its_package(
    tmp_path: Path, rel: str, source: str
) -> None:
    """``from pkg import sibling`` is about the sibling module, not about ``pkg``."""
    _write(tmp_path, "pinecone/async_client/pinecone.py", "")
    _write(tmp_path, "pinecone/async_client/async_index.py", "")
    _write(tmp_path, rel, "from __future__ import annotations\n" + source)
    assert check_layers(tmp_path) == ([], [])


def test_sibling_resource_import_still_breaks_c7(tmp_path: Path) -> None:
    _write(tmp_path, "pinecone/async_client/indexes.py", "")
    _write(
        tmp_path,
        "pinecone/async_client/pinecone.py",
        "from __future__ import annotations\nfrom . import indexes\n",
    )
    violations, _ = check_layers(tmp_path)
    assert [(v.contract.key, v.target) for v in violations] == [
        ("C7", "pinecone.async_client.indexes")
    ]


def test_marker_with_a_reason_excuses_the_line(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pinecone/_client.py",
        "from pinecone.client.indexes import Indexes"
        "  # sdk-lint: allow import-layer - needed at class creation\n",
    )
    assert check_layers(tmp_path) == ([], [])


def test_marker_inside_a_wrapped_import_excuses_it(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pinecone/_client.py",
        "from pinecone.client.indexes import (\n"
        "    Indexes,  # sdk-lint: allow import-layer - needed at class creation\n"
        ")\n",
    )
    assert check_layers(tmp_path) == ([], [])


def test_marker_without_a_reason_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pinecone/_client.py",
        "from pinecone.client.indexes import Indexes  # sdk-lint: allow import-layer\n",
    )
    violations, problems = check_layers(tmp_path)
    assert violations == []
    assert len(problems) == 1 and "has no reason" in problems[0]


def test_marker_that_excuses_nothing_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pinecone/_client.py",
        "import os  # sdk-lint: allow import-layer - left over\n",
    )
    violations, problems = check_layers(tmp_path)
    assert violations == []
    assert len(problems) == 1 and "excuses nothing" in problems[0]
