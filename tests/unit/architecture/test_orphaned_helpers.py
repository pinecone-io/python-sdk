"""Gate: pinecone/_internal/ helpers must not go orphaned unnoticed.

`scripts/find_orphaned_helpers.find_orphaned_helpers` re-derives, from the
current tree, which module-level helper functions are exercised only by
their own unit tests (or by nothing at all) with no caller reachable from
outside `pinecone/_internal/`. Ticket #337 found `build_create_body` in
that state; this test is the mechanism it built to keep finding the next
one, rather than a one-time list of today's findings.

`EXPECTED_ORPHANS` maps each helper that may stay unused to the reason: an entry in
the backlog of issue #479, or a helper merged ahead of the ticket that will call it.
A name outside it fails as a newly found orphan. A name in it that the detector no
longer reports fails too, because someone deleted the helper or gave it a caller.
"""

from __future__ import annotations

from pathlib import Path

from scripts.find_orphaned_helpers import find_orphaned_helpers
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import RULES, enforce, where_text

RULE = RULES["S1"]

EXPECTED_ORPHANS = dict.fromkeys(
    (
        "build_integrated_body",
        "_normalize_schema",
        "chunked",
        "with_progress",
        "validate_byoc_inputs",
        "validate_integrated_inputs",
        "_validate_deletion_protection",
    ),
    "found when this check was added, tracked in issue #479",
)


def _definition(name: str) -> str:
    return rf"^(async )?def {name}\b"


def test_no_new_orphaned_helpers() -> None:
    report = find_orphaned_helpers()
    found = {**report.orphaned, **report.unreferenced}
    violations, stale = without_listed(
        Path(__file__),
        EXPECTED_ORPHANS,
        [
            (
                name,
                f"{where_text(path, _definition(name))}  {name} has no caller outside its own tests",
            )
            for name, path in sorted(found.items())
        ],
    )
    enforce(
        RULE,
        violations,
        exemption="add the name and a reason to EXPECTED_ORPHANS in this file",
        stale=stale,
    )


def test_detector_flags_a_known_dead_function() -> None:
    """Self-test: the detector must flag a real no-caller function.

    Guards against the detector accidentally treating everything as live
    (e.g. an overbroad "live" seed) by asserting on one of the listed
    orphans directly, independent of the table above.
    """
    report = find_orphaned_helpers()
    assert "chunked" in report.orphaned
