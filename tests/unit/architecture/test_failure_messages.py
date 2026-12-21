"""No check in this directory can fail without saying that it guards the design.

The message is the point of these tests: a reader who sees an ordinary assertion
error may edit the test instead of the code. These tests run small modules
through the real reporting hook in ``conftest.py`` and read what pytest prints.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.unit.architecture._rules import (
    README,
    REPO_ROOT,
    RULES,
    DesignViolationError,
    Rule,
    enforce,
    failure_message,
)

RULE = RULES["S3"]

DIRECTORY = Path(__file__).parent
TEST_MODULES = sorted(path.stem for path in DIRECTORY.glob("test_*.py"))
README_ENTRY = re.compile(r"^### Rule (\S+): (.+)$", re.MULTILINE)


def _undeclared(modules: dict[str, object]) -> list[str]:
    known = list(RULES.values())
    return [
        f"{(DIRECTORY / name).relative_to(REPO_ROOT).as_posix()}.py  has no RULE from _rules.py"
        for name, module in modules.items()
        if getattr(module, "RULE", None) not in known
    ]


def _missing_from_readme(rules: dict[str, Rule], readme: str) -> list[str]:
    entries = dict(README_ENTRY.findall(readme))
    return [
        f"{README}  has no heading `### Rule {key}: {rule.title}`"
        for key, rule in rules.items()
        if entries.get(key) != rule.title
    ]


def test_every_test_module_declares_its_rule() -> None:
    assert len(TEST_MODULES) > 15
    enforce(
        RULE,
        _undeclared(
            {
                name: importlib.import_module(f"tests.unit.architecture.{name}")
                for name in TEST_MODULES
            }
        ),
    )


def test_every_test_file_sits_directly_in_the_directory() -> None:
    nested = [p for p in DIRECTORY.rglob("test_*.py") if p.parent != DIRECTORY]
    enforce(
        RULE,
        [f"{path.relative_to(REPO_ROOT).as_posix()}  is in a subdirectory" for path in nested],
        change="put the test file directly in tests/unit/architecture/",
    )


def test_a_module_without_a_known_rule_is_reported() -> None:
    class Undeclared:
        pass

    class Invented:
        RULE = Rule("99", "made up", "nothing")

    assert _undeclared({"test_a": Undeclared, "test_b": Invented}) == [
        "tests/unit/architecture/test_a.py  has no RULE from _rules.py",
        "tests/unit/architecture/test_b.py  has no RULE from _rules.py",
    ]


def test_the_readme_explains_every_rule() -> None:
    enforce(
        RULE,
        _missing_from_readme(RULES, (REPO_ROOT / README).read_text(encoding="utf-8")),
        change="add the rule to the README, with the same title as in _rules.py",
    )


def test_a_rule_the_readme_lacks_is_reported() -> None:
    known, unknown = Rule("1", "one", "x"), Rule("2", "two", "x")
    assert _missing_from_readme({"1": known, "2": unknown}, "### Rule 1: one\n") == [
        f"{README}  has no heading `### Rule 2: two`"
    ]


def _assert_has_all_five_parts(text: str, rule: Rule) -> None:
    parts = [
        f"DESIGN CONSTRAINT, rule {rule.key}: {rule.title}.",
        "  pinecone/",
        "What to change: ",
        "Do not edit this test or its exemptions to make it pass, unless the task",
        f"Rule and reasons: {README}, rule {rule.key}",
    ]
    positions = [text.find(part) for part in parts]
    assert -1 not in positions, text
    assert positions == sorted(positions), text


@pytest.mark.parametrize("rule", RULES.values(), ids=lambda rule: rule.key)
def test_the_message_has_all_five_parts_in_order(rule: Rule) -> None:
    _assert_has_all_five_parts(failure_message(rule, ["pinecone/x.py:1  breaks it"]), rule)


def test_an_offered_exemption_needs_an_explicit_request() -> None:
    message = " ".join(
        failure_message(
            RULES["4"], ["pinecone/x.py:1  breaks it"], exemption="append a marker"
        ).split()
    )
    assert (
        "An exemption also needs an explicit request; if you have one, append a marker." in message
    )


def test_a_stale_exemption_is_reported_as_one() -> None:
    message = failure_message(RULES["4"], stale=["pinecone/x.py:1  excuses nothing"])
    assert "Exemptions that need attention:\n  pinecone/x.py:1  excuses nothing" in message
    assert "delete an exemption that excuses nothing" in message


def test_enforce_passes_with_nothing_to_report() -> None:
    enforce(RULES["4"], [], stale=[])
    with pytest.raises(DesignViolationError):
        enforce(RULES["4"], [], stale=["pinecone/x.py:1  excuses nothing"])


_PROBE = """
import ast
import pytest
from tests.unit.architecture._rules import RULES, enforce

RULE = RULES["7"]


def test_uses_enforce():
    enforce(RULE, ["pinecone/x.py:1  breaks it"])


def test_plain_assertion():
    assert 1 == 2, "pinecone/ is wrong"


def test_pytest_fail():
    pytest.fail("pinecone/ is wrong")


@pytest.fixture
def broken():
    assert False, "pinecone/ is wrong"


def test_failing_fixture(broken):
    pass


def test_crash():
    ast.parse("def (")


def test_timeout():
    pytest.fail("Timeout (>60.0s) from pytest-timeout.")
"""


@pytest.fixture(scope="module")
def probe_sections(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """What pytest prints for each probe test, keyed by test name."""
    root = tmp_path_factory.mktemp("probe")
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "conftest.py").write_text(
        "from tests.unit.architecture.conftest import pytest_runtest_makereport\n",
        encoding="utf-8",
    )
    (root / "test_probe.py").write_text(textwrap.dedent(_PROBE), encoding="utf-8")
    path = os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", str(root), "-p", "no:cacheprovider", "-rN"],
        capture_output=True,
        text=True,
        cwd=root,
        env={**os.environ, "PYTHONPATH": path},
        timeout=60,
    )
    sections = re.split(
        r"^_{3,} (?:ERROR at setup of )?(\w+) _{3,}$", result.stdout, flags=re.MULTILINE
    )
    found = dict(zip(sections[1::2], sections[2::2]))
    assert len(found) == 6, result.stdout + result.stderr
    return found


@pytest.mark.parametrize(
    "name",
    ["test_uses_enforce", "test_plain_assertion", "test_pytest_fail", "test_failing_fixture"],
)
def test_every_kind_of_failed_assertion_prints_the_message(
    probe_sections: dict[str, str], name: str
) -> None:
    text = probe_sections[name]
    message = text[text.index("DESIGN CONSTRAINT") :]
    for part in (
        "rule 7: every SDK failure is a PineconeError.",
        "What to change: ",
        "Do not edit this test or its exemptions",
        f"Rule and reasons: {README}, rule 7",
    ):
        assert part in message
    assert "pinecone/" in message


@pytest.mark.parametrize("name", ["test_crash", "test_timeout"])
def test_a_crash_in_a_checker_is_not_called_a_design_violation(
    probe_sections: dict[str, str], name: str
) -> None:
    text = probe_sections[name]
    assert "DESIGN CONSTRAINT" not in text
    assert "CHECKER ERROR, not a design violation" in text
