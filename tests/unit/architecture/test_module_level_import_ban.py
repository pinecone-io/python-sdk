"""The ruff ``TID253`` ban on module-level imports of heavy or optional modules.

``pyproject.toml`` bans module-level imports of pandas, numpy, tqdm,
multiprocessing and the Rust extension ``pinecone._grpc`` under ``pinecone/``.
The lint job enforces it; this file proves the configuration is live, so
deleting or misspelling the setting fails a test instead of silently turning
the rule off.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.architecture._rules import RULES, CheckerError, enforce, where_text

RULE = RULES["11"]

REPO_ROOT = Path(__file__).resolve().parents[3]

BANNED = ("pandas", "numpy", "pinecone._grpc", "tqdm", "multiprocessing")


def _ruff(source: str, filename: str, *options: str) -> str:
    result = subprocess.run(  # noqa: S603 — fixed argv, source passed on stdin
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--output-format",
            "concise",
            "--stdin-filename",
            filename,
            *options,
            "-",
        ],
        input=source,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
    )
    if result.returncode not in (0, 1) or not result.stdout:
        raise CheckerError(f"ruff did not run:\n{result.stderr}")
    return result.stdout


def ban_is_in_force(module: str, *options: str) -> bool:
    """Whether ruff refuses a module-level import of *module* in the library."""
    source = f"from __future__ import annotations\n\nimport {module}\n"
    reported = _ruff(source, "pinecone/_tid253_probe.py", *options)
    return f"`{module}` is banned at the module level" in reported


@pytest.mark.parametrize("module", BANNED)
def test_module_level_import_is_flagged_in_the_library(module: str) -> None:
    if not ban_is_in_force(module):
        at = where_text(REPO_ROOT / "pyproject.toml", "^banned-module-level-imports")
        enforce(
            RULE,
            [f"{at}  ruff no longer refuses a module-level import of {module}"],
            change=f"put {module} back in banned-module-level-imports under "
            "[tool.ruff.lint.flake8-tidy-imports], the way the other optional modules are listed, "
            "and keep TID253 on in [tool.ruff.lint]",
        )


@pytest.mark.parametrize("option", ['lint.ignore = ["TID253"]', 'lint.select = ["E"]'])
@pytest.mark.parametrize("module", BANNED)
def test_check_flags_a_disabled_rule(module: str, option: str) -> None:
    assert not ban_is_in_force(module, "--config", option)


def test_a_ruff_that_cannot_start_is_a_checker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ruff.py").write_text("raise SystemExit('ruff is broken')\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with pytest.raises(CheckerError, match="ruff is broken"):
        _ruff("import pandas\n", "pinecone/_tid253_probe.py")


def test_function_local_and_type_checking_imports_are_allowed() -> None:
    source = (
        "from __future__ import annotations\n\n"
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n    import pandas\n\n\n"
        "def f() -> None:\n    import numpy\n    from pinecone import _grpc\n"
    )
    assert "TID253" not in _ruff(source, "pinecone/_tid253_probe.py")
