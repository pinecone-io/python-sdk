"""Every operation in the API spec has a conformance test that claims it.

The committed manifest lists the operations, so this needs no spec checkout. A test in
``tests/unit/conformance/`` claims one with ``@api_op("<surface>:<operationId>")``. An
operation left out on purpose is in ``COVERAGE_EXEMPTIONS`` in ``scripts/api_coverage.py``.

A new operation shows up here once ``scripts/api_coverage.py --write-manifest`` has run.
Whether the claiming test passes is for the unit tests to say.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from scripts.api_coverage import COVERAGE_EXEMPTIONS
from tests.unit import conformance
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import RULES, enforce, where_text
from tests.unit.conformance import manifest_operations
from tests.unit.conformance._registry import MANIFEST_PATH

RULE = RULES["15"]

REPO_ROOT = Path(__file__).resolve().parents[3]
EXEMPTIONS = REPO_ROOT / "scripts" / "api_coverage.py"

_NEVER_PASSES = {"skip", "xfail"}


def conformance_modules() -> list[ModuleType]:
    directory = Path(conformance.__file__).parent
    return [
        importlib.import_module(f"{conformance.__name__}.{path.stem}")
        for path in sorted(directory.glob("test_*.py"))
    ]


def claims_in(owner: Any) -> set[str]:
    """The operations claimed by the tests in a module or test class.

    A claim on a test marked ``skip`` or ``xfail`` does not count.
    """
    claimed: set[str] = set()
    for name, member in vars(owner).items():
        if inspect.isclass(member) and name.startswith("Test"):
            claimed |= claims_in(member)
        elif inspect.isfunction(member) and name.startswith("test"):
            marks = getattr(member, "pytestmark", [])
            if not _NEVER_PASSES & {mark.name for mark in marks}:
                claimed |= {mark.args[0] for mark in marks if mark.name == "api_op"}
    return claimed


def _in_manifest(op: str) -> str:
    return where_text(MANIFEST_PATH, f'"{op}": ')


def unclaimed(
    operations: Iterable[str], claimed: set[str], exemptions: Mapping[str, str]
) -> tuple[list[str], list[str]]:
    """Operations no test claims, and exemptions that excuse nothing."""
    return without_listed(
        EXEMPTIONS,
        exemptions,
        [
            (op, f"{_in_manifest(op)}  no conformance test claims {op}")
            for op in sorted(set(operations) - claimed)
        ],
    )


def test_every_operation_has_a_conformance_test() -> None:
    claimed = set().union(*map(claims_in, conformance_modules()))
    violations, stale = unclaimed(manifest_operations(), claimed, COVERAGE_EXEMPTIONS)
    enforce(
        RULE,
        violations,
        exemption="add the operation and a reason to COVERAGE_EXEMPTIONS in "
        "scripts/api_coverage.py",
        stale=stale,
    )


def test_the_scan_finds_operations_and_claims() -> None:
    assert len(manifest_operations()) > 100
    assert len(set().union(*map(claims_in, conformance_modules()))) > 100


OP = "db_control:list_indexes"
OTHER = "db_control:create_index"


def test_check_names_an_unclaimed_operation() -> None:
    violations, stale = unclaimed([OP, OTHER], {OTHER}, {})
    assert len(violations) == 1
    assert violations[0].startswith("tests/unit/conformance/manifest_")
    assert violations[0].endswith(f"no conformance test claims {OP}")
    assert stale == []


def test_check_accepts_an_exempt_operation() -> None:
    assert unclaimed([OP, OTHER], {OTHER}, {OP: "not shipped"}) == ([], [])


@pytest.mark.parametrize(
    ("operations", "claimed"), [([OP], {OP}), ([OTHER], {OTHER})], ids=["claimed", "gone"]
)
def test_check_reports_a_stale_exemption(operations: list[str], claimed: set[str]) -> None:
    violations, stale = unclaimed(operations, claimed, {OP: "not shipped"})
    assert violations == []
    assert len(stale) == 1
    assert f"{OP} is exempt but no longer breaks the rule" in stale[0]


def _claiming(*marks: pytest.MarkDecorator) -> Any:
    def test_claims() -> None:
        """Stands in for a conformance test."""

    for mark in marks:
        test_claims = mark(test_claims)
    return test_claims


def test_claims_come_only_from_tests_that_can_pass() -> None:
    claim = pytest.mark.api_op(OP)
    module: Any = ModuleType("test_example")
    assert claims_in(module) == set()

    module.helper = _claiming(claim)
    module.test_skipped = _claiming(claim, pytest.mark.skip(reason="no server"))
    module.test_gap = _claiming(claim, pytest.mark.xfail(strict=True))
    assert claims_in(module) == set()

    module.TestIndexes = type("TestIndexes", (), {"test_list": _claiming(claim)})
    assert claims_in(module) == {OP}
