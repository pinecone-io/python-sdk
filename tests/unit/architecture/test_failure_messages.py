"""No check in this directory can fail without saying that it guards the design.

The message is the point of these tests: a reader who sees an ordinary assertion
error may edit the test instead of the code. These tests run small modules
through the real reporting hook in ``conftest.py`` and read what pytest prints.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.unit.architecture._child import findings_from
from tests.unit.architecture._rules import (
    README,
    REPO_ROOT,
    RULES,
    CheckerError,
    DesignViolationError,
    Rule,
    enforce,
    failure_message,
    where,
    where_member,
)

RULE = RULES["S3"]

DIRECTORY = Path(__file__).parent
README_ENTRY = re.compile(r"^### Rule (\S+): (.+)$", re.MULTILINE)


def _test_files(directory: Path) -> list[Path]:
    """Every file under *directory* that pytest collects by default."""
    return sorted({*directory.rglob("test_*.py"), *directory.rglob("*_test.py")})


TEST_MODULES = [path.stem for path in _test_files(DIRECTORY) if path.parent == DIRECTORY]


def _undeclared(modules: dict[str, object]) -> list[str]:
    known = list(RULES.values())
    return [
        f"{(DIRECTORY / name).relative_to(REPO_ROOT).as_posix()}.py:1  has no RULE from _rules.py"
        for name, module in modules.items()
        if getattr(module, "RULE", None) not in known
    ]


def _missing_from_readme(rules: dict[str, Rule], readme: str) -> list[str]:
    entries = dict(README_ENTRY.findall(readme))
    return [
        f"{README}:1  has no heading `### Rule {key}: {rule.title}`"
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
    nested = [p for p in _test_files(DIRECTORY) if p.parent != DIRECTORY]
    enforce(
        RULE,
        [f"{path.relative_to(REPO_ROOT).as_posix()}:1  is in a subdirectory" for path in nested],
        change="put the test file directly in tests/unit/architecture/, the way test_no_orjson.py is",
    )


def test_both_names_pytest_collects_are_checked(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    names = ["nested/shape_test.py", "resource_shape_test.py", "test_shape.py"]
    for name in [*names, "_helper.py", "conftest.py"]:
        (tmp_path / name).touch()
    assert [p.relative_to(tmp_path).as_posix() for p in _test_files(tmp_path)] == names


def test_a_module_without_a_known_rule_is_reported() -> None:
    class Undeclared:
        pass

    class Invented:
        RULE = Rule("99", "made up", "nothing")

    assert _undeclared({"test_a": Undeclared, "test_b": Invented}) == [
        "tests/unit/architecture/test_a.py:1  has no RULE from _rules.py",
        "tests/unit/architecture/test_b.py:1  has no RULE from _rules.py",
    ]


def test_the_readme_explains_every_rule() -> None:
    enforce(
        RULE,
        _missing_from_readme(RULES, (REPO_ROOT / README).read_text(encoding="utf-8")),
        change="add the rule to the README, with the same title as in _rules.py, the way rule S1 is",
    )


def test_a_rule_the_readme_lacks_is_reported() -> None:
    known, unknown = Rule("1", "one", "x"), Rule("2", "two", "x")
    assert _missing_from_readme({"1": known, "2": unknown}, "### Rule 1: one\n") == [
        f"{README}:1  has no heading `### Rule 2: two`"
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


@pytest.mark.parametrize("rule", RULES.values(), ids=lambda rule: rule.key)
def test_the_default_advice_names_an_example_to_copy(rule: Rule) -> None:
    message = " ".join(failure_message(rule, ["pinecone/x.py:1  breaks it"]).split())
    advice = message.split("What to change: ")[1].split(" Do not edit this test")[0]
    assert ", the way " in advice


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
    assert (
        "Deleting one that no longer applies is right. If it is listed in a file under "
        "tests/unit/architecture/, the pull request then needs a maintainer to add the "
        "`architecture-change` label."
    ) in " ".join(message.split())


def test_enforce_passes_with_nothing_to_report() -> None:
    enforce(RULES["4"], [], stale=[])
    with pytest.raises(DesignViolationError):
        enforce(RULES["4"], [], stale=["pinecone/x.py:1  excuses nothing"])


def test_a_member_without_source_is_located_at_its_class() -> None:
    class Client:
        generated = functools.partial(print)

        def written(self) -> None: ...

    assert where_member(Client, "generated") == where(Client)
    assert where_member(Client, "written") == where(Client.written)


def test_a_child_reports_what_it_prints() -> None:
    assert findings_from("print('pinecone/x.py:1  breaks it')") == ["pinecone/x.py:1  breaks it"]


def test_a_child_that_crashes_is_a_checker_error() -> None:
    with pytest.raises(CheckerError, match="SyntaxError"):
        findings_from("compile('def (', 'x.py', 'exec')")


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


def test_nothing_raised():
    with pytest.raises(ValueError):
        str("pinecone/")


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

_MODULE_PROBES = {
    "test_module_assertion.py": """
from tests.unit.architecture._rules import RULES

RULE = RULES["7"]
assert 1 == 2, "pinecone/ is wrong"
""",
    "test_module_cycle.py": """
raise ImportError(
    "cannot import name 'x' from partially initialized module 'pinecone.x' "
    "(most likely due to a circular import)"
)
""",
    "test_module_crash.py": """
import a_module_that_does_not_exist
""",
}


@pytest.fixture(scope="module")
def probe_sections(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """What pytest prints for each probe, keyed by test name, or by file if it is not collected."""
    root = tmp_path_factory.mktemp("probe")
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "conftest.py").write_text(
        "from tests.unit.architecture.conftest import (\n"
        "    pytest_make_collect_report,\n"
        "    pytest_runtest_makereport,\n"
        ")\n",
        encoding="utf-8",
    )
    (root / "test_probe.py").write_text(textwrap.dedent(_PROBE), encoding="utf-8")
    for name, source in _MODULE_PROBES.items():
        (root / name).write_text(source, encoding="utf-8")
    path = os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(  # noqa: S603
        [
            *(sys.executable, "-m", "pytest", str(root), "-p", "no:cacheprovider", "-rN"),
            "--continue-on-collection-errors",
        ],
        capture_output=True,
        text=True,
        cwd=root,
        env={**os.environ, "PYTHONPATH": path},
        timeout=60,
    )
    sections = re.split(
        r"^_{3,} (?:ERROR at setup of |ERROR collecting )?([\w.]+) _{3,}$",
        result.stdout,
        flags=re.MULTILINE,
    )
    found = dict(zip(sections[1::2], sections[2::2]))
    assert len(found) == 7 + len(_MODULE_PROBES), result.stdout + result.stderr
    return found


def _probe_line(text: str) -> str:
    lines = _PROBE.splitlines()
    return f"test_probe.py:{lines.index(text) + 1}"


@pytest.mark.parametrize(
    ("name", "location"),
    [
        ("test_uses_enforce", "pinecone/x.py:1"),
        ("test_plain_assertion", _probe_line('    assert 1 == 2, "pinecone/ is wrong"')),
        ("test_pytest_fail", _probe_line('    pytest.fail("pinecone/ is wrong")')),
        ("test_nothing_raised", _probe_line("    with pytest.raises(ValueError):")),
        ("test_failing_fixture", _probe_line('    assert False, "pinecone/ is wrong"')),
        ("test_module_assertion.py", "test_module_assertion.py:5"),
    ],
)
def test_every_kind_of_failed_assertion_prints_the_message(
    probe_sections: dict[str, str], name: str, location: str
) -> None:
    text = probe_sections[name]
    message = text[text.index("DESIGN CONSTRAINT") :]
    for part in (
        "rule 7: every SDK failure is a PineconeError.",
        f"\n  {location}  ",
        "What to change: ",
        "Do not edit this test or its exemptions",
        f"Rule and reasons: {README}, rule 7",
    ):
        assert part in message


def test_an_import_cycle_that_stops_collection_is_reported_under_its_rule(
    probe_sections: dict[str, str],
) -> None:
    text = probe_sections["test_module_cycle.py"]
    assert "CHECKER ERROR" not in text
    message = text[text.index("DESIGN CONSTRAINT") :]
    for part in (
        f"rule S2: {RULES['S2'].title}.",
        "\n  test_module_cycle.py:2  import cycle: cannot import name 'x'",
        "What to change: break the import cycle",
        "Do not edit this test or its exemptions",
        f"Rule and reasons: {README}, rule S2",
    ):
        assert part in message


@pytest.mark.parametrize("name", ["test_crash", "test_timeout", "test_module_crash.py"])
def test_a_crash_in_a_checker_is_not_called_a_design_violation(
    probe_sections: dict[str, str], name: str
) -> None:
    text = probe_sections[name]
    assert "DESIGN CONSTRAINT" not in text
    assert "CHECKER ERROR, not a design violation" in text
