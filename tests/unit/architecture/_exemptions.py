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
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from tests.unit.architecture._rules import REPO_ROOT, where_text


@dataclass(frozen=True)
class Scan:
    """The Python files a check reads, as paths relative to the repository root."""

    directories: tuple[str, ...] = ("pinecone",)
    skips: tuple[str, ...] = ()


MARKERS: dict[str, Scan] = {
    "api-version-literal": Scan(
        directories=("pinecone", "tests"),
        skips=("pinecone/_internal/constants.py",),
    ),
    "import-layer": Scan(),
    "pinecone-host": Scan(),
    "raise-builtin": Scan(),
    "sleep": Scan(skips=("pinecone/_internal",)),
    "url-scheme": Scan(),
    "value-list": Scan(),
}
"""Every name a marker may allow, and the files its check reads.

A check that adds a marker adds its name here and gets its files from ``files_read_for``.
"""

_MARKER_START = re.compile(r"(?=#\s*sdk-lint:)")
_MARKER = re.compile(r"#\s*sdk-lint:\s*allow\s+(?P<name>[\w-]+)(?:\s+-(?:\s+(?P<reason>.*))?)?\s*")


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
    """One ``sdk-lint`` comment. *name* is empty if the comment is malformed."""

    line: int
    name: str
    reason: str


def how_to_mark(name: str) -> str:
    """The exemption text for ``enforce``: which marker to write, and where."""
    return f"append `# sdk-lint: allow {name} - <reason>` to the line"


def files_read_for(name: str, root: Path = REPO_ROOT) -> list[Path]:
    """The files under *root* that the check behind the *name* marker reads."""
    scan = MARKERS[name]
    skips = [root / skip for skip in scan.skips]
    return [
        path
        for directory in scan.directories
        for path in sorted((root / directory).rglob("*.py"))
        if not any(path.is_relative_to(skip) for skip in skips)
    ]


def _parse(line: int, text: str) -> Marker:
    match = _MARKER.fullmatch(text)
    if match is None:
        return Marker(line, "", "")
    return Marker(line, match.group("name"), (match.group("reason") or "").strip())


def markers_in(source: str) -> list[Marker]:
    """Every ``sdk-lint`` marker in *source*. One inside a string is not a marker."""
    return [
        _parse(token.start[0], text)
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        for text in _MARKER_START.split(token.string)
        if "sdk-lint:" in text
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


def _entry(name: str) -> str:
    return rf'^[ \t]*(?:"{re.escape(name)}"|{re.escape(name)}(?: -|[ \t]*$))'


def without_listed(
    table: Path,
    exemptions: Mapping[str, str],
    findings: Iterable[tuple[str, str]],
    owner: str = "",
    sites: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """The findings no entry of *exemptions* excuses, and what is wrong with its entries.

    Args:
        table: The file that holds the table.
        exemptions: Exempt name to reason. ``owner: name`` is the same as ``name``.
        findings: The name that breaks the rule and its ``path:line  problem`` text. A
            name may break the rule in several places.
        owner: What the findings are about, such as a class, if the table covers several.
        sites: Entry to its ``path:line``, for a table that can hold the same entry twice.
            Any other entry is located by its text.
    """
    found = list(findings)
    broken = {name for name, _ in found}
    names = {entry: entry.removeprefix(f"{owner}:").strip() for entry in exemptions}
    where = f" on {owner}" if owner else ""
    known = sites or {}
    problems = [
        f"{known.get(entry) or where_text(table, _entry(entry))}  {entry} is exempt{where} "
        + ("without a reason" if names[entry] in broken else "but no longer breaks the rule")
        for entry, reason in exemptions.items()
        if names[entry] not in broken or not reason.strip()
    ]
    return [text for name, text in found if name not in names.values()], problems


def names_listed_in(text: str) -> list[tuple[str, str]]:
    """``(name, reason)`` for each ``name - reason`` line of an allowlist file."""
    entries = []
    for raw in text.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            name, _, reason = line.partition(" - ")
            entries.append((name.strip().removesuffix(" -"), reason.strip()))
    return entries


def allowed_on(class_name: str, checked: Collection[str], text: str) -> dict[str, str]:
    """``{entry: reason}`` for one class of an allowlist file, each entry as written.

    A bare ``name`` is allowed on every class, ``Class: name`` on that class only.
    An entry for a class that is not in *checked* is included, so it matches no
    method and ``without_listed`` reports it as stale.
    """
    others = set(checked) - {class_name}
    return {
        entry: reason
        for entry, reason in names_listed_in(text)
        if entry.rpartition(":")[0] not in others
    }
