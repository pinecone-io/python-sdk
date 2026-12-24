#!/usr/bin/env python3
"""Fail a pull request that changes a design rule without the ``architecture-change`` label.

The easiest way past a failing architecture test is to edit the test. This check makes that
visible. It is a reminder and not a lock, because anyone who can push can add the label.

It looks at the files the pull request changes:

* Any change to the architecture tests, ``CODEOWNERS``, this script or its workflow needs
  the label.
* ``pyproject.toml`` and ``on-push.yml`` change often, so only the ruff import bans and the
  ``Architecture`` job count.

Everything comes from the GitHub API through ``gh``. The pull request's own code is never
checked out or run. The workflow runs this file from the default branch, so a pull request
can't edit the check that judges it.

Usage: ``GH_TOKEN=... python3 scripts/check_architecture_label.py OWNER/REPO NUMBER``
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any

LABEL = "architecture-change"
GUARDED = (
    "tests/unit/architecture/",
    ".github/CODEOWNERS",
    ".github/workflows/architecture-label.yml",
    "scripts/check_architecture_label.py",
)
PYPROJECT = "pyproject.toml"
CI_WORKFLOW = ".github/workflows/on-push.yml"
PAGE_SIZE = 100

Fetch = Callable[..., str]


def fetch(path: str, *, raw: bool = False) -> str:
    """GET *path* from the GitHub API. A file that doesn't exist reads as empty text."""
    accept = "application/vnd.github.raw+json" if raw else "application/vnd.github+json"
    result = subprocess.run(
        ["gh", "api", "-H", f"Accept: {accept}", path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode == 0:
        return result.stdout
    if raw and "HTTP 404" in result.stderr:
        return ""
    raise SystemExit(f"Could not read {path} from GitHub: {result.stderr.strip()}")


def import_bans(pyproject: str) -> str:
    """The ruff import-ban tables of a ``pyproject.toml``, without comments."""
    kept = []
    inside = False
    for line in _without_comments(pyproject):
        if line.startswith("["):
            inside = line.startswith("[tool.ruff.lint.flake8-tidy-imports")
        if inside:
            kept.append(line)
    return "\n".join(kept)


def architecture_job(workflow: str) -> str:
    """The ``architecture`` job of ``on-push.yml``, without comments."""
    kept = []
    inside = False
    for line in _without_comments(workflow):
        if re.match(r" {0,2}\S", line):
            inside = line.startswith("  architecture:")
        if inside:
            kept.append(line)
    return "\n".join(kept)


def _without_comments(text: str) -> Iterator[str]:
    for line in text.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            yield line.rstrip()


PARTLY_GUARDED: dict[str, tuple[str, Callable[[str], str]]] = {
    PYPROJECT: ("the ruff import bans", import_bans),
    CI_WORKFLOW: ("the Architecture job", architecture_job),
}


def changed_paths(get: Fetch, repo: str, pull: dict[str, Any]) -> list[str]:
    """Every path the pull request touches, with the old path of a renamed file."""
    files: list[dict[str, Any]] = []
    page = 1
    while True:
        query = f"per_page={PAGE_SIZE}&page={page}"
        batch = json.loads(get(f"repos/{repo}/pulls/{pull['number']}/files?{query}"))
        files += batch
        if len(batch) < PAGE_SIZE:
            break
        page += 1
    if len(files) < pull["changed_files"]:
        raise SystemExit(
            f"GitHub listed {len(files)} of the {pull['changed_files']} files this pull request "
            "changes, so this check can't judge it. Split the pull request."
        )
    return sorted(
        {file[key] for file in files for key in ("filename", "previous_filename") if key in file}
    )


def design_changes(get: Fetch, repo: str, pull: dict[str, Any]) -> list[str]:
    """What the pull request changes that holds a design rule, one line per file."""
    paths = changed_paths(get, repo, pull)
    found = [path for path in paths if path.startswith(GUARDED)]
    partly = [path for path in paths if path in PARTLY_GUARDED]
    if partly:
        head = pull["head"]["sha"]
        comparison = json.loads(get(f"repos/{repo}/compare/{pull['base']['sha']}...{head}"))
        before = comparison["merge_base_commit"]["sha"]
        for path in partly:
            what, read = PARTLY_GUARDED[path]
            old, new = (
                read(get(f"repos/{repo}/contents/{path}?ref={ref}", raw=True))
                for ref in (before, head)
            )
            if old != new:
                found.append(f"{path} ({what})")
    return found


def failure(changes: list[str]) -> str:
    listed = "\n".join(f"  {change}" for change in changes)
    return f"""This pull request changes a design rule, and it has no `{LABEL}` label.

{listed}

If you changed one of these to make a failing check pass, undo that and change your code
instead. The rules and their reasons are in tests/unit/architecture/README.md.

Deleting an exemption that no longer applies is correct. Keep the deletion, and ask a
maintainer to add the `{LABEL}` label.

If the change to the rule was asked for, say so in the pull request description. A
maintainer then adds the `{LABEL}` label, and this check runs again. Don't add the label
yourself unless you are a maintainer."""


def main(get: Fetch, repo: str, number: str) -> int:
    pull = json.loads(get(f"repos/{repo}/pulls/{number}"))
    changes = design_changes(get, repo, pull)
    if not changes:
        print("This pull request changes no design rule.")
        return 0
    if LABEL in {label["name"] for label in pull["labels"]}:
        print(f"This pull request changes a design rule and has the `{LABEL}` label:")
        print("\n".join(f"  {change}" for change in changes))
        return 0
    print(failure(changes))
    return 1


if __name__ == "__main__":
    raise SystemExit(main(fetch, *sys.argv[1:3]))
