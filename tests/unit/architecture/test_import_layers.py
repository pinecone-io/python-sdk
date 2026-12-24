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
* C7 client modules and package ``__init__`` files import resource modules only
  lazily, inside a function or under ``TYPE_CHECKING``. This is what makes
  ``from pinecone import Pinecone`` load a couple of dozen modules instead of a
  hundred.
* C8 sync and async code never import each other. They share ``_internal`` and
  ``models``.
* C9 ``pinecone.models`` and ``pinecone.schema_builder`` never import a client, a
  resource, ``pinecone.admin`` or the HTTP client at runtime.
* C10 only the root package itself imports from ``pinecone`` directly. The exceptions
  are in ``ROOT_IMPORTS``.
* C11 only a backwards-compatibility module imports from a path in ``OLD_PATHS``. The
  root package may do so under ``TYPE_CHECKING``.
* C12 only ``pinecone/_internal/http_client.py`` imports ``httpx`` at runtime.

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

from tests.unit.architecture._exemptions import (
    Finding,
    files_read_for,
    how_to_mark,
    without_listed,
    without_marked,
)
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
OLD_NAMES_RULE = RULES["9"]
HTTP_RULE = RULES["5"]

REPO_ROOT = Path(__file__).resolve().parents[3]

SYNC = ("pinecone._client", "pinecone.client", "pinecone.index", "pinecone.grpc")
ASYNC = ("pinecone.async_client",)
OLD_PATHS = (
    "pinecone.__interface__",
    "pinecone._legacy",
    "pinecone.admin.resources",
    "pinecone.config",
    "pinecone.control",
    "pinecone.core",
    "pinecone.data",
    "pinecone.db_control",
    "pinecone.db_data",
    "pinecone.exceptions",
    "pinecone.inference",
    "pinecone.models.assistant._mixin",
    "pinecone.pinecone",
    "pinecone.pinecone_asyncio",
    "pinecone.utils.response_info",
)

_VERSION = "the release workflows write the version into pinecone/__init__.py"
ROOT_IMPORTS = {
    "pinecone._internal.http_client: __version__": _VERSION,
    "pinecone.grpc: __version__": _VERSION,
}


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
            and _under(dst, *CLIENT_MODULES, *RESOURCE_PACKAGES)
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
    Contract(
        "C9",
        "models never import clients, resources, admin or the HTTP client at runtime",
        "pass the value in from the caller, the way Assistants._attach_ref hands each "
        "AssistantModel its namespace, or import it under `if TYPE_CHECKING:` if it is only an "
        "annotation",
        lambda src, dst, kind: (
            kind != "typing"
            and _under(src, "pinecone.models", "pinecone.schema_builder")
            and _under(dst, *CLIENT_MODULES, *RESOURCE_PACKAGES, "pinecone._internal.http_client")
        ),
    ),
    Contract(
        "C11",
        "current code never imports from a backwards-compatibility path",
        "import from the module that defines the name, not from its old path, the way "
        "pinecone/_client.py imports IndexEmbed from pinecone.models.indexes.index_embed",
        lambda src, dst, kind: (
            _under(dst, *OLD_PATHS)
            and not _under(src, *OLD_PATHS)
            and not (src == "pinecone" and kind == "typing")
        ),
        OLD_NAMES_RULE,
    ),
    Contract(
        "C12",
        "only pinecone/_internal/http_client.py imports httpx at runtime",
        "send the request through the client's self._http, the way pinecone/client/backups.py "
        "does, or import httpx under `if TYPE_CHECKING:` if it is only an annotation",
        lambda src, dst, kind: (
            kind != "typing" and _under(dst, "httpx") and src != "pinecone._internal.http_client"
        ),
        HTTP_RULE,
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


def check_layers(root: Path) -> tuple[list[Violation], list[str]]:
    """Contract violations under ``root/pinecone``, and problems with markers."""
    violations: list[Violation] = []
    marker_problems: list[str] = []
    files = files_read_for("import-layer", root)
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


@pytest.mark.parametrize(
    "rule", [RULE, LAZY_RULE, OLD_NAMES_RULE, HTTP_RULE], ids=lambda rule: f"rule {rule.key}"
)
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


def unlisted_old_paths(root: Path) -> list[str]:
    """Modules that call themselves a backwards-compatibility shim but are not in OLD_PATHS."""
    found = []
    for path in files_read_for("import-layer", root):
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        module = _module_name(path, root)[0]
        says_so = doc.startswith(
            ("Backwards-compatibility shim", "Backwards-compatibility re-export")
        )
        if says_so and not _under(module, *OLD_PATHS):
            rel = path.relative_to(root).as_posix()
            found.append(f"{rel}:1  {module} is not in OLD_PATHS")
    return found


def test_every_backwards_compatibility_module_is_in_old_paths() -> None:
    enforce(
        OLD_NAMES_RULE,
        unlisted_old_paths(REPO_ROOT),
        change="add the new path to OLD_PATHS in this file, next to pinecone.exceptions; that "
        "extends the rule and is not an exemption",
    )


def test_every_old_path_exists() -> None:
    modules = {_module_name(path, REPO_ROOT)[0] for path in files_read_for("import-layer")}
    assert set(OLD_PATHS) <= modules


def root_imports(root: Path) -> list[tuple[str, str]]:
    """``(module: name, path:line  problem)`` for each name a module takes from the root package."""
    files = files_read_for("import-layer", root)
    known = frozenset(_module_name(path, root)[0] for path in files) | {"pinecone._grpc"}
    found = []
    for path in files:
        module, is_package = _module_name(path, root)
        if module == "pinecone":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        targets: dict[int, set[str]] = {}
        for site in iter_import_sites(tree, module, is_package, known):
            targets.setdefault(site.lineno, set()).add(site.target)
        for lineno, names in targets.items():
            if "pinecone" not in names:
                continue
            children = {name for name in names if name.count(".") == 1}
            for name in sorted(children - known) or ([] if children else ["pinecone.*"]):
                leaf = name.removeprefix("pinecone.")
                where = f"{path.relative_to(root).as_posix()}:{lineno}"
                text = f"{where}  imports {leaf} from the root package, which breaks C10"
                found.append((f"{module}: {leaf}", text))
    return found


def test_only_the_root_package_imports_from_pinecone_directly() -> None:
    violations, stale = without_listed(Path(__file__), ROOT_IMPORTS, root_imports(REPO_ROOT))
    enforce(
        RULE,
        violations,
        change="import from the module that defines the name, the way pinecone/client/backups.py "
        "imports BackupModel from pinecone.models.backups.model, or pass the value in from the "
        "caller",
        exemption="add the module, the name and a reason to ROOT_IMPORTS in this file",
        stale=stale,
    )


def test_scan_is_not_vacuous() -> None:
    """Guard against a scan that walks no files and passes vacuously."""
    files = files_read_for("import-layer")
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
        ("pinecone/models/thing.py", "from pinecone.index import Index\n", "C9"),
        ("pinecone/models/a/b.py", "def f():\n    from pinecone.admin.admin import Admin\n", "C9"),
        ("pinecone/models/thing.py", "from pinecone.async_client.batch import x\n", "C9"),
        ("pinecone/models/thing.py", "from pinecone._internal.http_client import x\n", "C9"),
        ("pinecone/schema_builder.py", "from pinecone.client.indexes import Indexes\n", "C9"),
        ("pinecone/_client.py", "from pinecone.inference.models import IndexEmbed\n", "C11"),
        (
            "pinecone/client/indexes.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pinecone.db_control import X\n",
            "C11",
        ),
        ("pinecone/models/thing.py", "def f():\n    from ..exceptions import X\n", "C11"),
        ("pinecone/index/__init__.py", "from pinecone._legacy import async_req\n", "C11"),
        ("pinecone/__init__.py", "from pinecone.exceptions import X\n", "C11"),
        ("pinecone/client/things.py", "import httpx\n", "C12"),
        ("pinecone/client/things.py", "def f():\n    from httpx import Client\n", "C12"),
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
        ("pinecone/models/thing.py", "from pinecone._internal.validation import x\n"),
        ("pinecone/client/indexes.py", "from pinecone.utils.filter_builder import Field\n"),
        ("pinecone/client/indexes.py", "from pinecone._internal.config import PineconeConfig\n"),
        ("pinecone/db_control/models/thing.py", "from pinecone.db_control.enums import X\n"),
        (
            "pinecone/__init__.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pinecone.exceptions import X\n",
        ),
        ("pinecone/_internal/http_client.py", "import httpx\n"),
        (
            "pinecone/client/things.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import httpx\n",
        ),
        (
            "pinecone/models/thing.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pinecone.index import Index\n",
        ),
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


def test_check_catches_an_unlisted_compatibility_module(tmp_path: Path) -> None:
    doc = '"""Backwards-compatibility shim for :mod:`pinecone`."""\n'
    _write(tmp_path, "pinecone/data/__init__.py", doc)
    assert unlisted_old_paths(tmp_path) == []
    _write(tmp_path, "pinecone/old_things.py", doc)
    assert unlisted_old_paths(tmp_path) == [
        "pinecone/old_things.py:1  pinecone.old_things is not in OLD_PATHS"
    ]


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("from pinecone import Pinecone", "Pinecone"),
        ("def f():\n    from pinecone import Pinecone", "Pinecone"),
        ("from .. import Pinecone", "Pinecone"),
        ("import pinecone", "*"),
        ("from pinecone import *", "*"),
    ],
)
def test_check_catches_an_import_from_the_root(tmp_path: Path, source: str, name: str) -> None:
    _write(tmp_path, "pinecone/models/thing.py", source + "\n")
    [(key, text)] = root_imports(tmp_path)
    assert key == f"pinecone.models.thing: {name}"
    assert text.startswith("pinecone/models/thing.py:")


def test_an_import_from_the_root_is_reported_by_name(tmp_path: Path) -> None:
    _write(tmp_path, "pinecone/admin/admin.py", "from pinecone import Index, __version__\n")
    assert [key for key, _ in root_imports(tmp_path)] == [
        "pinecone.admin.admin: Index",
        "pinecone.admin.admin: __version__",
    ]


@pytest.mark.parametrize(
    ("rel", "source"),
    [
        ("pinecone/__init__.py", "from pinecone import Pinecone\n"),
        ("pinecone/models/thing.py", "from pinecone import errors\n"),
        ("pinecone/models/thing.py", "import pinecone.errors\n"),
        ("pinecone/models/thing.py", "from pinecone.errors import X\n"),
        ("pinecone/grpc/__init__.py", "from pinecone import _grpc\n"),
    ],
)
def test_check_allows_imports_that_are_not_from_the_root(
    tmp_path: Path, rel: str, source: str
) -> None:
    _write(tmp_path, "pinecone/errors/__init__.py", "")
    _write(tmp_path, rel, source)
    assert root_imports(tmp_path) == []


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
