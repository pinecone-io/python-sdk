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
    import json, sys
    before = set(sys.modules)
    exec(compile(sys.argv[1], "<entry point>", "exec"))
    print(json.dumps(sorted(set(sys.modules) - before)))
    """
)


def loaded_by(statement: str) -> set[str]:
    """Modules a fresh interpreter loads to run *statement*."""
    result = subprocess.run(  # noqa: S603 — fixed argv; statement comes from the table above
        [sys.executable, "-E", "-s", "-c", _PROGRAM, statement],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
    )
    if result.returncode != 0:
        raise CheckerError(f"{statement!r} failed:\n{result.stderr[-3000:]}")
    return set(json.loads(result.stdout.strip().splitlines()[-1]))


def over_budget(budget: Budget, loaded: set[str]) -> set[str]:
    """The forbidden prefixes *loaded* reaches."""
    return {
        prefix
        for prefix in budget.forbidden
        if any(m == prefix or m.startswith(prefix + ".") for m in loaded)
    }


@pytest.mark.timeout(120)
@pytest.mark.parametrize("budget", BUDGETS, ids=[b.statement for b in BUDGETS])
def test_entry_point_stays_within_its_import_budget(budget: Budget) -> None:
    here = f"{Path(__file__).relative_to(REPO_ROOT).as_posix()}  {budget.statement!r}"
    reached = over_budget(budget, loaded_by(budget.statement))
    violations, stale = without_listed(
        here,
        budget.excused,
        [(module, f"{here} now loads {module}") for module in sorted(reached)],
    )
    enforce(
        RULE,
        violations,
        change="move the import that loads the module into the function that needs it, or under "
        f"`if TYPE_CHECKING:`; `python -X importtime -c '{budget.statement}'` shows which module "
        "did it",
        exemption="add the module to this entry's `excused` with the reason",
        stale=stale,
    )


def test_budget_catches_a_deliberate_violation() -> None:
    """Touching a resource namespace loads its module; a budget that forbids it must fail."""
    budget = Budget(
        'from pinecone import Pinecone; Pinecone(api_key="x").indexes', ("pinecone.client",)
    )
    assert over_budget(budget, loaded_by(budget.statement)) == {"pinecone.client"}


def test_the_resource_list_covers_every_package() -> None:
    assert {
        "pinecone.client.backups",
        "pinecone.async_client.collections",
        "pinecone.admin.projects",
        "pinecone.grpc.namespaces",
    } <= set(RESOURCES)
    assert not {"pinecone.async_client.pinecone", "pinecone.admin.admin"} & set(RESOURCES)
