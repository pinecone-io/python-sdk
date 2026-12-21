#!/usr/bin/env python3
"""Fail when a public release commit was squashed or rebased into main.

``scripts/sync_to_public.sh`` only fast-forwards, so the next public sync is
refused once public main is no longer an ancestor of main.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLIC_URL = "https://github.com/pinecone-io/python-sdk.git"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    return result.returncode == 0


def _trees_missing_from(repo: Path, tip: str, other: str) -> dict[str, str]:
    log = _git(repo, "log", "--format=%H %T", tip, f"^{other}")
    return dict(line.split() for line in log.splitlines())


def find_copied_commit(repo: Path, internal: str, public: str) -> str | None:
    """Find a public commit that ``internal`` holds as a copy.

    Trees alone are not enough: they differ when main moved on before the squash.
    """
    internal_trees = set(_trees_missing_from(repo, internal, public).values())
    cherry = _git(repo, "cherry", internal, public)
    same_patch = {line[2:] for line in cherry.splitlines() if line.startswith("- ")}
    for commit, tree in _trees_missing_from(repo, public, internal).items():
        if tree in internal_trees or commit in same_patch:
            return commit
    return None


def check(repo: Path, internal_ref: str, public_url: str) -> int:
    if _git(repo, "rev-parse", "--is-shallow-repository") == "true":
        print("::error::This clone is shallow. Fetch the full history of main and rerun.")
        return 2

    internal = _git(repo, "rev-parse", "--verify", f"{internal_ref}^{{commit}}")
    _git(repo, "fetch", "--quiet", "--no-tags", public_url, "refs/heads/main")
    public = _git(repo, "rev-parse", "--verify", "FETCH_HEAD^{commit}")

    if _is_ancestor(repo, public, internal):
        return 0

    copied = find_copied_commit(repo, internal, public)
    if copied is None:
        subject = _git(repo, "log", "-1", "--format=%s", public)
        print(
            f"::notice::Public main is at {public} ({subject}), which main does not contain yet. "
            'A sync-back PR is pending. Merge it with "Create a merge commit".'
        )
        return 0

    subject = _git(repo, "log", "-1", "--format=%s", copied)
    print(
        f"::error::Public commit {copied} ({subject}) was squashed or rebased into main, so "
        "public main is no longer an ancestor of main and the next scripts/sync_to_public.sh "
        f"push will be refused. To fix it, open a PR into main that merges public commit {public} "
        'with no content change, and merge that PR with "Create a merge commit". '
        "Never squash or rebase it."
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that main still contains public main.")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--internal-ref", default="HEAD")
    parser.add_argument("--public-url", default=DEFAULT_PUBLIC_URL)
    args = parser.parse_args(argv)
    try:
        return check(args.repo, args.internal_ref, args.public_url)
    except subprocess.CalledProcessError as exc:
        print(exc.stderr, file=sys.stderr)
        print("::error::Could not compare main with public main. The git error is in the log.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
