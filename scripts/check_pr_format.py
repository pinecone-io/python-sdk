"""Check a pull request's title and description against the house format.

The title must be a Conventional Commits title. The description must have
``## Problem``, ``## Solution``, ``## User impact``, ``## Concepts used``,
``## Notes for reviewers`` and ``## Testing / Evidence`` sections, in that order,
each non-empty, with a fenced code block under User impact. The description
must not cite server source: the server repository, its crates or service
paths. The SDK's own ``rust/src`` paths are fine.

Reads ``PR_TITLE`` and ``PR_BODY`` from the environment and exits 1 with one
``::error::`` annotation per problem found.
"""

from __future__ import annotations

import os
import re
import sys

TYPES = (
    "feat",
    "fix",
    "docs",
    "refactor",
    "test",
    "chore",
    "ci",
    "build",
    "perf",
    "style",
    "revert",
)
SECTION_PURPOSES = {
    "Problem": "what is wrong or missing today",
    "Solution": "what this change does about it",
    "User impact": "what changes for callers, shown in a fenced code block",
    "Concepts used": (
        "a short explanation that teaches an unfamiliar reviewer the concepts the change relies on"
    ),
    "Notes for reviewers": "what to pay attention to",
    "Testing / Evidence": "tests added or changed, plus any one-off verification performed",
}
SECTIONS = tuple(SECTION_PURPOSES)
FORMAT_POINTER = (
    "Expected format: title 'type(scope)!: description'; body with "
    + ", ".join(f"'## {s}'" for s in SECTIONS)
    + " in that order ('## User impact' contains a fenced code block), then optional notes."
)

_SERVER_REF_RE = re.compile(
    r"\bpinecone-db\b"
    r"|(?<![\w.-])(?:pc|svc)-[a-z0-9]+(?:-[a-z0-9]+)*/[\w./:-]*"
    r"|(?<![\w.-])svc-[a-z0-9]+(?:-[a-z0-9]+)*",
    re.IGNORECASE,
)
SERVER_REF_ADVICE = (
    "describe server behavior as the SDK observes it (status, error message, response), "
    "without citing server source."
)

_TITLE_RE = re.compile(r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()]*)\))?(?P<bang>!)?: (?P<desc>.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t#]*$")
_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}(?=[^`]*$)|~{3,})(?P<rest>.*)$")


def check_title(title: str) -> list[str]:
    title = title.lstrip()
    match = _TITLE_RE.match(title)
    if match is None:
        return [
            f"Title {title!r} is not 'type(optional-scope)!: description' "
            "(a type, a colon and a space)."
        ]
    errors = []
    pr_type = match.group("type")
    if pr_type != pr_type.lower():
        errors.append(f"Title type {pr_type!r} must be lower-case.")
    if pr_type.lower() not in TYPES:
        errors.append(f"Title type {pr_type!r} is not one of: {', '.join(TYPES)}.")
    if match.group("scope") is not None and not match.group("scope").strip():
        errors.append("Title scope is empty; drop the parentheses or name a scope.")
    if not match.group("desc").strip():
        errors.append("Title description after ': ' is empty.")
    return errors


def _split_sections(body: str) -> list[tuple[str, list[str], bool]]:
    """Return (heading, content lines, has code block) per level-2 heading outside fences."""
    sections: list[tuple[str, list[str], bool]] = []
    fence = ""
    for line in body.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        match = _FENCE_RE.match(line)
        if fence:
            if (
                match
                and match.group("fence")[0] == fence[0]
                and len(match.group("fence")) >= len(fence)
                and not match.group("rest").strip()
            ):
                fence = ""
        elif match:
            fence = match.group("fence")
            if sections:
                sections[-1] = (sections[-1][0], sections[-1][1], True)
        heading = None if fence or match else _HEADING_RE.match(line)
        if heading and len(heading.group(1)) == 2:
            sections.append((heading.group(2).strip(), [], False))
        elif sections:
            sections[-1][1].append(line)
    return sections


def check_body(body: str) -> list[str]:
    sections: dict[str, list[str]] = {}
    code_blocks: dict[str, bool] = {}
    for name, lines, has_code in _split_sections(body or ""):
        sections.setdefault(name.lower(), lines)
        code_blocks.setdefault(name.lower(), has_code)

    errors = [
        f"Missing '## {s}' heading: {SECTION_PURPOSES[s]}."
        for s in SECTIONS
        if s.lower() not in sections
    ]
    present = [s.lower() for s in SECTIONS if s.lower() in sections]
    found = [name for name in sections if name in present]
    if found != present:
        errors.append(
            f"Sections are out of order: found {', '.join(found)}; expected {', '.join(SECTIONS)}."
        )
    errors += [
        f"'## {s}' section is empty."
        for s in SECTIONS
        if s.lower() in sections and not "".join(sections[s.lower()]).strip()
    ]
    if "user impact" in sections and not code_blocks["user impact"]:
        errors.append("'## User impact' has no fenced code block (```).")
    return errors


def check_server_refs(body: str) -> list[str]:
    refs = list(dict.fromkeys(m.group(0) for m in _SERVER_REF_RE.finditer(body or "")))
    if not refs:
        return []
    cited = ", ".join(repr(r) for r in refs)
    return [f"Description references server internals ({cited}); {SERVER_REF_ADVICE}"]


def main() -> int:
    body = os.environ.get("PR_BODY", "")
    errors = (
        check_title(os.environ.get("PR_TITLE", "")) + check_body(body) + check_server_refs(body)
    )
    if not errors:
        print("PR title and description match the expected format.")
        return 0
    for error in errors:
        print(f"::error::{error}")
    print(f"::error::{FORMAT_POINTER}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
