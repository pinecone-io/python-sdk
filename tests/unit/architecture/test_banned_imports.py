"""The ruff ``TID251`` bans on requests, pydantic, json and orjson are in force.

``pyproject.toml`` bans those modules under ``pinecone/`` and the lint job enforces it. A
misspelled or deleted line there would switch a ban off without failing anything, so this
file runs ruff on a small source and fails if the ban is not reported. It also fails if an
ignore in ``pyproject.toml`` or a ``noqa`` comment lets a banned import into the library.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import REPO_ROOT, RULES, CheckerError, enforce

RULE = RULES["5"]

BANNED = {
    "requests": ("5", "send the request through self._http, as pinecone/client/backups.py does"),
    "json": (
        "5",
        "use pinecone._internal.json_codec, as pinecone/_internal/adapters/_decode.py does",
    ),
    "orjson": (
        "5",
        "use pinecone._internal.json_codec, as pinecone/_internal/adapters/_decode.py does",
    ),
    "pydantic": (
        "12",
        "define the model as a msgspec.Struct with StructDictMixin, as "
        "pinecone/models/assistant/options.py does",
    ),
}
EXEMPT_FILES = {
    "pinecone/_internal/json_codec.py": "its JSONDecodeError subclasses the standard one, so "
    "callers catching that keep working",
}


def _ruff(*arguments: str, source: str | None = None, cwd: Path = REPO_ROOT) -> list[Any]:
    """The ``TID251`` findings ruff gives under this repository's settings."""
    result = subprocess.run(  # noqa: S603
        [
            *(sys.executable, "-m", "ruff", "check", "--no-cache", "--select", "TID251"),
            *("--config", str(REPO_ROOT / "pyproject.toml"), "--output-format", "json"),
            *arguments,
        ],
        input=source,
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=60,
    )
    if result.returncode not in (0, 1):
        raise CheckerError(result.stderr)
    findings: list[Any] = json.loads(result.stdout)
    return findings


def ban_problem(module: str, *options: str) -> str | None:
    """What is wrong with the ban on *module*, if anything."""
    key, _ = BANNED[module]
    for source in (f"import {module}\n", f"def f() -> None:\n    import {module}\n"):
        found = _ruff(*options, "--stdin-filename", "pinecone/_tid251_probe.py", "-", source=source)
        messages = [
            finding["message"]
            for finding in found
            if finding["message"].startswith(f"`{module}` is banned")
        ]
        if not messages:
            return f"ruff no longer refuses an import of {module}"
        if f"Design constraint, rule {key} " not in messages[0]:
            return f"the message for {module} does not say it is a design constraint, rule {key}"
    return None


def exempt_files(copy: Path, *options: str) -> list[tuple[str, str]]:
    """Each library file in which ruff accepts a banned import.

    Ruff reads *copy*, which gets a file of the same name for each file of the library,
    holding one banned import.
    """
    names = [
        path.relative_to(REPO_ROOT).as_posix() for path in (REPO_ROOT / "pinecone").rglob("*.py")
    ]
    for name in names:
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        (copy / name).write_text("import json\n")
    found = _ruff(*options, "pinecone", cwd=copy)
    refused = {
        Path(finding["filename"]).resolve().relative_to(copy.resolve()).as_posix()
        for finding in found
    }
    return [
        (name, f"{name}  ruff accepts a banned import here")
        for name in names
        if name not in refused
    ]


def suppressed_imports(*arguments: str, source: str | None = None) -> list[str]:
    """Each banned import that a ``noqa`` comment hides from the lint job."""
    return [
        f"{Path(finding['filename']).relative_to(REPO_ROOT).as_posix()}:"
        f"{finding['location']['row']}  {finding['message'].split(':')[0]}, and a noqa hides it"
        for finding in _ruff("--ignore-noqa", *arguments, source=source)
    ]


@pytest.mark.parametrize("module", BANNED)
def test_the_ban_is_in_force(module: str) -> None:
    problem = ban_problem(module)
    key, use = BANNED[module]
    enforce(
        RULES[key],
        [] if problem is None else [f"pyproject.toml  {problem}"],
        change=f"restore the ban on {module} under "
        f"[tool.ruff.lint.flake8-tidy-imports.banned-api], and in the code {use}",
    )


def test_no_other_library_file_is_exempt_from_the_bans(tmp_path: Path) -> None:
    violations, stale = without_listed(
        f"{Path(__file__).relative_to(REPO_ROOT).as_posix()} EXEMPT_FILES",
        EXEMPT_FILES,
        exempt_files(tmp_path),
    )
    enforce(
        RULE,
        violations,
        change="remove the ignore from pyproject.toml, and use pinecone._internal.json_codec or "
        "self._http, the way pinecone/client/backups.py does",
        exemption="add the file and a reason to EXEMPT_FILES in this file",
        stale=stale,
    )


def test_no_noqa_hides_a_banned_import() -> None:
    enforce(
        RULE,
        suppressed_imports("pinecone"),
        change="remove the import, and use pinecone._internal.json_codec or self._http, the way "
        "pinecone/client/backups.py does",
    )


@pytest.mark.parametrize("module", BANNED)
def test_check_flags_a_deleted_ban(module: str) -> None:
    others = ", ".join(f'"{name}" = {{msg = "x"}}' for name in BANNED if name != module)
    option = f"lint.flake8-tidy-imports.banned-api = {{{others}}}"
    assert (
        ban_problem(module, "--config", option) == f"ruff no longer refuses an import of {module}"
    )


def test_check_flags_a_message_that_does_not_name_the_rule() -> None:
    option = 'lint.flake8-tidy-imports.banned-api = {"requests" = {msg = "Use httpx"}}'
    assert "does not say it is a design constraint" in str(
        ban_problem("requests", "--config", option)
    )


@pytest.mark.parametrize("code", ["TID251", "TID", "ALL"])
def test_check_flags_an_ignore_for_another_library_file(code: str, tmp_path: Path) -> None:
    option = f'lint.extend-per-file-ignores = {{"pinecone/client/back*.py" = ["{code}"]}}'
    exempt = {name for name, _ in exempt_files(tmp_path, "--config", option)}
    assert exempt - EXEMPT_FILES.keys() == {
        "pinecone/client/backups.py",
        "pinecone/client/backup_schedules.py",
    }


def test_check_flags_a_noqa_on_a_banned_import() -> None:
    probe = ("--stdin-filename", "pinecone/_tid251_probe.py", "-")
    (problem,) = suppressed_imports(*probe, source="import requests  # noqa: TID251\n")
    assert problem.startswith("pinecone/_tid251_probe.py:1  `requests` is banned")
