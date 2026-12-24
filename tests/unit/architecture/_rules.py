"""The design rules, and the one failure message every check in this directory uses.

A check collects its findings and hands them to :func:`enforce`. An assertion
that fails any other way gets the same message from ``conftest.py``, which reads
the module's ``RULE``. A checker that cannot do its job raises
:class:`CheckerError`, which is reported as a crash and never as a violation.
"""

from __future__ import annotations

import inspect
import re
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
README = "tests/unit/architecture/README.md"

_WIDTH = 88


@dataclass(frozen=True)
class Rule:
    """One design rule: its README key, what it says, and what to do when code breaks it."""

    key: str
    title: str
    change: str


RULES: dict[str, Rule] = {
    rule.key: rule
    for rule in (
        Rule(
            "1",
            "operations live on resource objects, not on the client",
            "move the operation to a resource class and reach it through a lazy, cached "
            "property on the client, the way pc.backups.create() works",
        ),
        Rule(
            "2",
            "resources load on first use and are cached",
            "import the resource class inside the property that builds it, or under "
            "`if TYPE_CHECKING:` for an annotation, the way Pinecone.backups does",
        ),
        Rule(
            "3",
            "sync, async and gRPC clients offer the same methods",
            "add the method to the other clients in the same change, with the same "
            "parameters and defaults, the way Backups and AsyncBackups match",
        ),
        Rule(
            "4",
            "imports point one way",
            "move the shared code to pinecone/_internal or pinecone/models, or pass the "
            "value in from the caller, the way pinecone/_internal/indexes_helpers.py "
            "serves both the sync and the async client",
        ),
        Rule(
            "5",
            "one HTTP client and one JSON encoder send every request",
            "send the request through the client's self._http with the body as json=, the "
            "way pinecone/client/backups.py does",
        ),
        Rule(
            "6",
            "the server decides which values are valid",
            "send the value as the caller wrote it and let the server answer, and decode a "
            "response value this version does not know, the way BackupModel.status does",
        ),
        Rule(
            "7",
            "every SDK failure is a PineconeError",
            "raise or subclass a class from pinecone/errors/exceptions.py, adding the "
            "builtin as a second base if callers may catch it, the way PineconeValueError does",
        ),
        Rule(
            "8",
            "calls are keyword-only, and data-plane requests take timeout=",
            "put `*` after the leading identifier, decorate the class with "
            "@keyword_only_methods, and pass timeout= to the request, the way "
            "pinecone/client/documents.py does",
        ),
        Rule(
            "9",
            "old names forward to their replacement and do nothing else",
            "move the logic into the replacement method or a shared helper and leave one "
            "call behind, the way Pinecone.delete_index does",
        ),
        Rule(
            "10",
            "list() on a new resource returns a paginator over every item",
            "return Paginator[Item] or AsyncPaginator[Item] from list(), and give the "
            "method that returns one page a name of its own, the way Assistants does",
        ),
        Rule(
            "11",
            "import pinecone stays cheap",
            "move the import into the function that needs it, the way "
            "pinecone/_internal/dataframe.py imports pandas, or export the name through "
            "_LAZY_IMPORTS in pinecone/__init__.py",
        ),
        Rule(
            "12",
            "responses are msgspec structs that share to_dict()",
            "define the response as a msgspec.Struct with kw_only=True and StructDictMixin (or "
            "DictLikeStruct, if a field is named keys, values or items), the way "
            "ListAssistantsResponse in pinecone/models/assistant/list.py does",
        ),
        Rule(
            "13",
            "API versions, hosts and paths come from one place",
            "import the version or host from pinecone/_internal/constants.py, build URLs "
            "with normalize_host(), and encode each path value with quote(value, safe=''), the "
            "way pinecone/client/backups.py does",
        ),
        Rule(
            "14",
            "waiting uses the shared helper",
            "wait for an index to be ready with poll_index_until_ready or "
            "async_poll_index_until_ready, and in any other wait compute each sleep with "
            "poll_sleep_seconds and check the limit with validate_wait_timeout, all in "
            "pinecone/_internal/indexes_helpers.py, the way Indexes.delete does",
        ),
        Rule(
            "15",
            "unit tests are sealed, and every API operation has a conformance test",
            "add a test under tests/unit/conformance/ that claims the operation with "
            "@api_op, the way test_db_control_backups_2026_07.py does",
        ),
        Rule(
            "S1",
            "every internal helper has a caller",
            "delete the helper and its test, or call it from the code it was written for, the way "
            "Indexes.delete calls poll_sleep_seconds",
        ),
        Rule(
            "S2",
            "public type hints resolve at runtime",
            "import the annotated name where typing.get_type_hints() can find it, the way "
            "pinecone/schema_builder.py does",
        ),
        Rule(
            "S3",
            "every check in this directory explains its failure",
            "give the test module a RULE from _rules.py and report findings with enforce(), "
            "the way test_no_orjson.py does",
        ),
    )
}

BREAK_THE_CYCLE = (
    "break the import cycle: move one import under `if TYPE_CHECKING:` or into the "
    "function that needs it, the way pinecone/_internal/indexes_helpers.py imports IndexModel"
)


class DesignViolationError(AssertionError):
    """A design rule is broken. The message is complete, so it is shown without a traceback."""


class CheckerError(Exception):
    """A checker could not do its job, which says nothing about the design."""


def _paragraph(text: str) -> str:
    return textwrap.fill(text, _WIDTH, break_long_words=False, break_on_hyphens=False)


def failure_message(
    rule: Rule,
    violations: Iterable[str] = (),
    *,
    change: str | None = None,
    exemption: str | None = None,
    stale: Iterable[str] = (),
) -> str:
    """The text of a failure: rule, violations, fix, what not to edit, where to read more.

    Args:
        rule: The rule that is broken.
        violations: One ``path:line  what is wrong`` entry per finding.
        change: What to change in the code. Defaults to the rule's own advice.
        exemption: How to record an exemption, for a rule that has them.
        stale: Exemptions that are malformed or excuse nothing, as ``path:line  problem``.
    """
    found, leftover = list(violations), list(stale)
    parts = [
        f"DESIGN CONSTRAINT, rule {rule.key}: {rule.title}.\n"
        + _paragraph(
            "This test records a design decision. Your change breaks the design, so change "
            "the design of your code."
        )
    ]
    if found:
        parts.append("\n".join(f"  {line}" for line in found))
        parts.append(_paragraph(f"What to change: {change or rule.change}."))
    if leftover:
        parts.append(
            "Exemptions that need attention:\n" + "\n".join(f"  {line}" for line in leftover)
        )
        parts.append(
            _paragraph(
                "What to change: delete an exemption that excuses nothing, and give every "
                "other one a reason. Deleting one that no longer applies is right. If it is "
                "listed in a file under tests/unit/architecture/, the pull request then needs a "
                "maintainer to add the `architecture-change` label."
            )
        )
    instruction = (
        "Do not edit this test or its exemptions to make it pass, unless the task explicitly "
        "asks for a change to this design rule. If it does, say so in the pull request."
    )
    if exemption:
        instruction += (
            f" An exemption also needs an explicit request; if you have one, {exemption}."
        )
    parts.append(_paragraph(instruction) + f"\nRule and reasons: {README}, rule {rule.key}")
    return "\n\n".join(parts)


def enforce(
    rule: Rule,
    violations: Iterable[str] = (),
    *,
    change: str | None = None,
    exemption: str | None = None,
    stale: Iterable[str] = (),
) -> None:
    """Fail with :func:`failure_message` if there is any violation or stale exemption."""
    found, leftover = list(violations), list(stale)
    if found or leftover:
        raise DesignViolationError(
            failure_message(rule, found, change=change, exemption=exemption, stale=leftover)
        )


def where(obj: Any) -> str:
    """``path:line`` of a function, class or property, relative to the repository root."""
    target: Any = obj.fget if isinstance(obj, property) else obj
    target = inspect.unwrap(target)
    path = Path(inspect.getsourcefile(target) or "")
    return _shown(path, inspect.getsourcelines(target)[1])


def where_member(cls: type, name: str) -> str:
    """``path:line`` of a class member, or of the class if the member has no source of its own."""
    try:
        return where(getattr(cls, name))
    except (TypeError, OSError):
        return where(cls)


def where_text(path: Path, pattern: str) -> str:
    """``path:line`` of the first line in *path* that matches *pattern*, or of line 1."""
    text = path.read_text(encoding="utf-8")
    match = re.search(pattern, text, re.MULTILINE)
    return _shown(path, text.count("\n", 0, match.start()) + 1 if match else 1)


def _shown(path: Path, line: int) -> str:
    path = path.resolve()
    shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
    return f"{shown.as_posix()}:{line}"
