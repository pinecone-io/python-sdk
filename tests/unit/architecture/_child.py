"""Checks that need a fresh interpreter, and how they report what they find.

The child prints one ``path:line  what is wrong`` entry per violation and exits
0 whether or not it found any. A nonzero exit therefore always means the check
itself stopped, for example on a syntax error in a module it imports.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import traceback
from pathlib import Path

from tests.unit.architecture._rules import REPO_ROOT, CheckerError

PACKAGE_DIR = REPO_ROOT / "pinecone"


def findings_from(program: str) -> list[str]:
    """The violations *program* prints when a fresh interpreter runs it."""
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-E", "-s", "-c", textwrap.dedent(program)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
    )
    if result.returncode != 0:
        raise CheckerError(f"the child interpreter failed:\n{result.stderr[-3000:]}")
    return result.stdout.splitlines()


def raised_at(error: BaseException) -> str:
    """``path:line`` of the innermost ``pinecone/`` frame *error* passed through."""
    frame = [
        frame
        for frame in traceback.extract_tb(error.__traceback__)
        if Path(frame.filename).resolve().is_relative_to(PACKAGE_DIR)
    ][-1]
    path = Path(frame.filename).resolve().relative_to(REPO_ROOT)
    return f"{path.as_posix()}:{frame.lineno}"
