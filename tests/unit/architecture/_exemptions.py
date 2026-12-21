"""The two ways a design rule records an exemption, and how each one goes stale.

A rule about lines of code excuses one with a marker on the line::

    raise KeyError(key)  # sdk-lint: allow raise-builtin - callers catch KeyError

A rule about names excuses one with an entry in a table, ``{name: reason}``.

Both need a reason, and both are reported once they excuse nothing. Adding either
one is a change to the design rule, so it needs an explicit request.
"""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

MARKER_NAMES = frozenset(
    {"api-version-literal", "import-layer", "pinecone-host", "raise-builtin", "url-scheme"}
)
"""Every name a marker may allow. A check that adds a marker adds its name here."""

_MARKER = re.compile(r"#\s*sdk-lint:\s*allow\b\s*(?P<name>[\w-]*)\s*(?:-\s+(?P<reason>.*))?$")


@dataclass(frozen=True)
class Finding:
    """One place that breaks a rule. A marker on any line up to *last_line* excuses it."""

    path: str
    line: int
    detail: str
    last_line: int = 0

    def __str__(self) -> str:
        return f"{self.path}:{self.line}  {self.detail}"


@dataclass(frozen=True)
class Marker:
    line: int
    name: str
    reason: str


def how_to_mark(name: str) -> str:
    """The exemption text for ``enforce``: which marker to write, and where."""
    return f"append `# sdk-lint: allow {name} - <reason>` to the line"


def markers_in(source: str) -> list[Marker]:
    """Every ``sdk-lint`` marker in *source*. One inside a string is not a marker."""
    return [
        Marker(token.start[0], match.group("name"), (match.group("reason") or "").strip())
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and (match := _MARKER.search(token.string))
    ]


def without_marked(
    name: str, path: str, source: str, findings: Iterable[Finding]
) -> tuple[list[Finding], list[str]]:
    """The findings in one file that no *name* marker excuses, and what is wrong with its markers."""
    markers = {marker.line: marker for marker in markers_in(source) if marker.name == name}
    used: set[int] = set()
    remaining = []
    for finding in findings:
        lines = range(finding.line, max(finding.line, finding.last_line) + 1)
        excusing = [line for line in lines if line in markers]
        used.update(excusing)
        if not excusing:
            remaining.append(finding)
    problems = []
    for line, marker in sorted(markers.items()):
        if line not in used:
            problems.append(f"{path}:{line}  this {name} marker excuses nothing")
        elif not marker.reason:
            problems.append(f"{path}:{line}  this {name} marker has no reason")
    return remaining, problems


def without_listed(
    table: str, exemptions: Mapping[str, str], findings: Mapping[str, str]
) -> tuple[list[str], list[str]]:
    """The findings no entry of *exemptions* excuses, and what is wrong with its entries.

    Args:
        table: Where the table is, as ``path`` or ``path NAME``, for the messages.
        exemptions: Exempt name to reason.
        findings: Name that breaks the rule to its ``path:line  problem`` text.
    """
    remaining = [text for name, text in findings.items() if name not in exemptions]
    problems = [
        f"{table}  {name} is exempt but no longer breaks the rule"
        if name not in findings
        else f"{table}  {name} is exempt without a reason"
        for name, reason in exemptions.items()
        if name not in findings or not reason.strip()
    ]
    return remaining, problems


def names_listed_in(text: str) -> list[tuple[str, str]]:
    """``(name, reason)`` for each ``name - reason`` line of an allowlist file."""
    entries = []
    for raw in text.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            name, _, reason = line.partition(" - ")
            entries.append((name.strip().removesuffix(" -"), reason.strip()))
    return entries
