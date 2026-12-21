#!/usr/bin/env python3
"""Fail on comments in the repository's Python files.

Code carries its own meaning through names, types and docstrings, so the check
allows a comment only when a tool reads it:

- ``# noqa``, ``# noqa: E501``, ``# type: ignore``, ``# type: ignore[code]``,
  ``# pragma: no cover``, ``# fmt: off`` and ``# isort: skip``. Several can share
  one comment (``# type: ignore[x]  # noqa: F401``), with no other text.
- The repository's own lint markers, which take a reason after the marker:
  ``# api-version-literal: ok - <reason>``, ``# raise-builtin: <reason>``,
  ``# sdk-lint: allow <rule>`` and ``# docs-lint: allow <rule>``.
- A shebang on line 1, and a PEP 263 encoding cookie where Python reads one: on a
  line of its own, either line 1 or line 2 below a blank or comment-only line.

With no arguments, checks every Python file git lists outside ``rust/``, except
the paths in ``PENDING``, which still hold comments and leave the list once
clean. It checks paths given as arguments whether pending or not.

Prints ``path:line:col: comment`` for each comment found and exits 1 if there is
one, or if a ``PENDING`` entry no longer holds any.
"""

from __future__ import annotations

import argparse
import codecs
import io
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PREFIXES = ("rust/",)

PENDING: tuple[str, ...] = (
    "docs/conf.py",
    "pinecone/__init__.py",
    "pinecone/_client.py",
    "pinecone/_internal/",
    "pinecone/_legacy/",
    "pinecone/admin/",
    "pinecone/async_client/",
    "pinecone/client/",
    "pinecone/config/",
    "pinecone/db_control/",
    "pinecone/errors/",
    "pinecone/grpc/",
    "pinecone/index/",
    "pinecone/inference/",
    "pinecone/models/",
    "pinecone/schema_builder.py",
    "pinecone/utils/",
    "scripts/api_coverage.py",
    "scripts/bump_version.py",
    "scripts/check_docs_urls.py",
    "scripts/check_redirect_anchors.py",
    "scripts/e2e_upsert_size_split.py",
    "scripts/generate_init_stub.py",
    "scripts/lint_docstrings.py",
    "scripts/repl.py",
    "scripts/version_sentinel_probe.py",
    "tests/factories.py",
    "tests/integration/",
    "tests/live_suite.py",
    "tests/smoke/",
    "tests/unit/",
)

_CHAINABLE_DIRECTIVE = re.compile(
    r"""
    \#\s*
    (?:
        (?i:noqa)(?::\s*[A-Z]+[0-9]+(?:[\s,]+[A-Z]+[0-9]+)*)?
      | type:\s*ignore(?:\[[\w\s,-]+\])?
      | pragma:\s*no\s+(?:cover|branch)
      | fmt:\s*(?:on|off|skip)
      | isort:\s*(?:skip_file|skip|off|on)
    )
    \s*(?=\#|$)
    """,
    re.VERBOSE,
)
_MARKER_WITH_REASON = re.compile(
    r"\#\s*(?:api-version-literal:\s*ok\b|raise-builtin:|sdk-lint:\s*allow\s|docs-lint:\s*allow\s)"
)
_ENCODING_COOKIE = re.compile(rb"[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")
_BLANK_OR_COMMENT_LINE = re.compile(rb"[ \t\f]*(?:#|$)")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    col: int
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}:{self.col}: {self.text}"


def is_allowed(comment: str, line: int, col: int) -> bool:
    """Whether a comment token is a directive some tool reads."""
    comment = comment.rstrip()
    if line == 1 and col == 0 and comment.startswith("#!"):
        return True
    pos = 0
    while pos < len(comment):
        if _MARKER_WITH_REASON.match(comment, pos):
            return True
        directive = _CHAINABLE_DIRECTIVE.match(comment, pos)
        if directive is None:
            return False
        pos = directive.end()
    return True


def encoding_cookie_line(source: bytes) -> int | None:
    """The line of the PEP 263 encoding cookie Python honors in ``source``, if any."""
    for number, text in enumerate(source.splitlines()[:2], start=1):
        if _ENCODING_COOKIE.match(text):
            return number
        if not _BLANK_OR_COMMENT_LINE.match(text):
            return None
    return None


def scan_source(source: bytes, path: str) -> list[Finding]:
    """Every comment in ``source`` that is not an allowed directive.

    Raises:
        SyntaxError: ``source`` is not valid Python.
        tokenize.TokenError: ``source`` ends inside a bracket or string.
    """
    findings = []
    cookie_line = encoding_cookie_line(source.removeprefix(codecs.BOM_UTF8))
    for token in tokenize.tokenize(io.BytesIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line, col = token.start
        if line != cookie_line and not is_allowed(token.string, line, col):
            findings.append(Finding(path, line, col + 1, token.string.rstrip()))
    return findings


def repository_files(root: Path) -> list[str]:
    """Tracked and untracked, non-ignored Python files under ``root``, relative to it."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py", "*.pyi"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return sorted(
        {rel for rel in listed if not rel.startswith(EXCLUDED_PREFIXES) and (root / rel).is_file()}
    )


def pending_entry(rel: str, pending: tuple[str, ...]) -> str | None:
    """The ``pending`` entry covering ``rel``: a directory ending in ``/`` or an exact file."""
    for entry in pending:
        if rel == entry or (entry.endswith("/") and rel.startswith(entry)):
            return entry
    return None


def _expand(paths: list[Path]) -> list[tuple[str, Path]]:
    files = []
    for path in paths:
        candidates = sorted(path.rglob("*.py*")) if path.is_dir() else [path]
        for candidate in candidates:
            if candidate.suffix in (".py", ".pyi"):
                resolved = candidate.resolve()
                rel = (
                    resolved.relative_to(REPO_ROOT).as_posix()
                    if resolved.is_relative_to(REPO_ROOT)
                    else candidate.as_posix()
                )
                files.append((rel, candidate))
    return files


def run(files: list[tuple[str, Path]], pending: tuple[str, ...]) -> list[str]:
    """Problems found in ``files``, one printable line each."""
    problems: list[str] = []
    stale = set(pending)
    for rel, path in files:
        try:
            found = scan_source(path.read_bytes(), rel)
        except (SyntaxError, tokenize.TokenError) as exc:
            problems.append(f"{rel}: cannot tokenize: {exc}")
            continue
        entry = pending_entry(rel, pending)
        if entry is None:
            problems.extend(str(finding) for finding in found)
        elif found:
            stale.discard(entry)
    problems.extend(
        f"{entry}: holds no comments; remove it from PENDING in scripts/check_comments.py"
        for entry in sorted(stale)
    )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail on comments in Python files.")
    parser.add_argument(
        "paths", nargs="*", type=Path, help="files or directories; default: the whole repository"
    )
    args = parser.parse_args(argv)
    if args.paths:
        problems = run(_expand(args.paths), ())
    else:
        files = [(rel, REPO_ROOT / rel) for rel in repository_files(REPO_ROOT)]
        problems = run(files, PENDING)
    for problem in problems:
        print(problem)
    if problems:
        print(
            f"\n{len(problems)} problem(s). Comments are banned: carry the meaning in a name or "
            "a docstring, or delete the comment. See the module docstring of "
            "scripts/check_comments.py for the directives that are allowed.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
