"""What each public entry point is allowed to load.

The root package resolves its exports lazily so that ``import pinecone`` loads
one module and ``from pinecone import Pinecone`` loads a couple of dozen. That
is easy to lose: one module-level import in the wrong file drags the whole
async client, the gRPC extension or pandas into every program that touches the
SDK, and no functional test notices. Each case below runs one statement in a
fresh interpreter and lists modules it must not load. Forbidden sets, not
module counts, so ordinary growth does not fail the test.

A module listed in ``forbidden`` also forbids its submodules. An entry point
that must, for now, load something it forbids names it in ``excused`` with the
reason; an excuse for a module that is no longer loaded fails, so it is
removed once the cause is fixed.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._import_scan import is_resource_module
from tests.unit.architecture._rules import RULES, CheckerError, enforce

RULE = RULES["11"]

REPO_ROOT = Path(__file__).resolve().parents[3]

OPTIONAL = ("pandas", "numpy", "tqdm", "multiprocessing", "pinecone._grpc")
TRANSPORT = ("httpx", "anyio", "h2", "pinecone._internal.http_client")
SYNC = ("pinecone.client", "pinecone._client", "pinecone.index")
CLIENTS = ("pinecone.async_client", "pinecone.admin", "pinecone.grpc")
RESOURCES = tuple(
    name
    for path in sorted((REPO_ROOT / "pinecone").rglob("*.py"))
    if path.stem != "__init__"
    and is_resource_module(
        name := path.relative_to(REPO_ROOT).with_suffix("").as_posix().replace("/", ".")
    )
)


@dataclass(frozen=True)
class Budget:
    statement: str
    forbidden: tuple[str, ...]
    excused: dict[str, str] = field(default_factory=dict)


BUDGETS = (
    Budget("import pinecone", (*OPTIONAL, *TRANSPORT, *CLIENTS, "msgspec", "asyncio")),
    Budget(
        "from pinecone import PineconeError",
        (*OPTIONAL, *TRANSPORT, *CLIENTS, "msgspec", "asyncio"),
    ),
    Budget("from pinecone import Vector", (*OPTIONAL, *TRANSPORT, *CLIENTS, *RESOURCES)),
    Budget("from pinecone import DenseVectorQuery", (*OPTIONAL, *TRANSPORT, *CLIENTS, *RESOURCES)),
    Budget(
        "from pinecone import Pinecone",
        (*OPTIONAL, *CLIENTS, *RESOURCES, "anyio", "h2", "pinecone.index"),
    ),
    Budget(
        'from pinecone import Pinecone; Pinecone(api_key="x")',
        (*OPTIONAL, *CLIENTS, *RESOURCES, "pinecone.index"),
    ),
    Budget(
        'from pinecone import Pinecone; Pinecone(api_key="x").index(host="http://127.0.0.1:9")',
        (*OPTIONAL, *CLIENTS),
    ),
    Budget(
        "from pinecone import AsyncPinecone",
        (*OPTIONAL, *RESOURCES, "pinecone.admin", "pinecone.grpc"),
    ),
    Budget(
        "from pinecone.async_client.indexes import AsyncIndexes",
        (*OPTIONAL, *SYNC, "pinecone.admin", "pinecone.grpc"),
    ),
    Budget(
        "from pinecone import AsyncIndex",
        (*OPTIONAL, *RESOURCES, "pinecone.admin", "pinecone.grpc"),
    ),
    Budget(
        "from pinecone import Admin",
        (*OPTIONAL, *RESOURCES, "pinecone.async_client", "pinecone.grpc"),
    ),
    Budget(
        "from pinecone.grpc import GrpcIndex",
        (*OPTIONAL, *RESOURCES, "pinecone.async_client"),
    ),
)

_PROGRAM = textwrap.dedent(
    """
    import json, os, sys
    root = os.getcwd() + os.sep
    package = os.path.join(root, "pinecone") + os.sep
    importers = {}

    class RecordImporter:
        def find_spec(self, name, path=None, target=None):
            frame = sys._getframe(1)
            while frame and not frame.f_code.co_filename.startswith(package):
                frame = frame.f_back
            if frame:
                file = frame.f_code.co_filename[len(root):].replace(os.sep, "/")
                importers.setdefault(name, f"{file}:{frame.f_lineno}")

    before = set(sys.modules)
    sys.meta_path.insert(0, RecordImporter())
    statement, *forbidden = sys.argv[1:]
    missing = set()
    try:
        exec(compile(statement, "<entry point>", "exec"))
    except ModuleNotFoundError as exc:
        if not {exc.name, (exc.name or "").split(".")[0]} & set(forbidden):
            raise
        missing.add(exc.name)
    loaded = sorted(set(sys.modules) - before | missing)
    print(json.dumps({name: importers.get(name, "pinecone/__init__.py:1") for name in loaded}))
    """
)


def loaded_by(budget: Budget) -> dict[str, str]:
    """Modules a fresh interpreter loads to run the statement, with the import that loads each.

    The import is the ``path:line`` of the nearest ``pinecone/`` frame. A forbidden
    module that is not installed counts as loaded, because the statement asks for it.
    """
    result = subprocess.run(  # noqa: S603 — fixed argv; statement comes from the table above
        [sys.executable, "-E", "-s", "-c", _PROGRAM, budget.statement, *budget.forbidden],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
    )
    if result.returncode != 0:
        raise CheckerError(f"{budget.statement!r} failed:\n{result.stderr[-3000:]}")
    loaded: dict[str, str] = json.loads(result.stdout.strip().splitlines()[-1])
    return loaded


def over_budget(budget: Budget, loaded: dict[str, str]) -> dict[str, str]:
    """The forbidden prefixes *loaded* reaches, with the import that reaches each."""
    reached: dict[str, str] = {}
    for prefix in budget.forbidden:
        for module, site in loaded.items():
            if module == prefix or module.startswith(prefix + "."):
                reached.setdefault(prefix, site)
    return reached


def excuse_sites(budget: Budget, table: Path) -> dict[str, str]:
    """``path:line`` of each ``excused`` entry of *budget* in *table*."""
    shown = table.relative_to(REPO_ROOT) if table.is_relative_to(REPO_ROOT) else table
    return {
        key.value: f"{shown.as_posix()}:{key.lineno}"
        for call in ast.walk(ast.parse(table.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call) and call.args
        if isinstance(call.args[0], ast.Constant) and call.args[0].value == budget.statement
        for argument in call.keywords
        if argument.arg == "excused" and isinstance(argument.value, ast.Dict)
        for key in argument.value.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }


def judged(budget: Budget, reached: dict[str, str], table: Path) -> tuple[list[str], list[str]]:
    """The modules over *budget* that it does not excuse, and what is wrong with its excuses."""
    return without_listed(
        table,
        budget.excused,
        [
            (module, f"{site}  {budget.statement!r} now loads {module} here")
            for module, site in sorted(reached.items())
        ],
        owner=repr(budget.statement),
        sites=excuse_sites(budget, table),
    )


@pytest.mark.timeout(120)
@pytest.mark.parametrize("budget", BUDGETS, ids=[b.statement for b in BUDGETS])
def test_entry_point_stays_within_its_import_budget(budget: Budget) -> None:
    violations, stale = judged(
        budget, over_budget(budget, loaded_by(budget)), Path(__file__).resolve()
    )
    enforce(
        RULE,
        violations,
        change="move the import that loads the module into the function that needs it, or under "
        "`if TYPE_CHECKING:`, the way pinecone/_internal/dataframe.py imports pandas; "
        f"`python -X importtime -c '{budget.statement}'` shows which module "
        "did it",
        exemption="add the module to this entry's `excused` with the reason",
        stale=stale,
    )


def test_budget_catches_a_deliberate_violation() -> None:
    """Touching a resource namespace loads its module; a budget that forbids it must fail."""
    budget = Budget(
        'from pinecone import Pinecone; Pinecone(api_key="x").indexes', ("pinecone.client",)
    )
    reached = over_budget(budget, loaded_by(budget))
    assert list(reached) == ["pinecone.client"]
    assert reached["pinecone.client"].startswith("pinecone/_client.py:")


@pytest.mark.parametrize(
    ("reason", "reached", "problem"),
    [
        ("why", {}, "but no longer breaks the rule"),
        ("", {"httpx": "pinecone/x.py:1"}, "without a reason"),
    ],
)
def test_a_bad_excuse_is_located_in_its_own_budget(
    reason: str, reached: dict[str, str], problem: str, tmp_path: Path
) -> None:
    table = tmp_path / "budgets.py"
    table.write_text(
        "BUDGETS = (\n"
        '    Budget("import a", ("httpx",), excused={"httpx": "why"}),\n'
        "    Budget(\n"
        '        "import b",\n'
        "        (\n"
        '            "httpx",\n'
        "        ),\n"
        "        excused={\n"
        f'            "httpx": "{reason}",\n'
        "        },\n"
        "    ),\n"
        ")\n"
    )
    budget = Budget("import b", ("httpx",), excused={"httpx": reason})
    assert judged(budget, reached, table) == (
        [],
        [f"{table.as_posix()}:9  httpx is exempt on 'import b' {problem}"],
    )


def test_a_forbidden_module_that_is_not_installed_is_still_over_budget() -> None:
    statement = "import zz_not_installed"
    assert list(loaded_by(Budget(statement, ("zz_not_installed",)))) == ["zz_not_installed"]
    with pytest.raises(CheckerError, match="zz_not_installed"):
        loaded_by(Budget(statement, ("pandas",)))


def test_the_resource_list_covers_every_package() -> None:
    assert {
        "pinecone.client.backups",
        "pinecone.async_client.collections",
        "pinecone.admin.projects",
        "pinecone.grpc.namespaces",
    } <= set(RESOURCES)
    assert not {"pinecone.async_client.pinecone", "pinecone.admin.admin"} & set(RESOURCES)
