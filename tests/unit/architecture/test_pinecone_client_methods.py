"""The Pinecone clients gain no new public top-level methods without review.

Control-plane operations belong under a resource property (``pc.indexes``,
``pc.collections``, ``pc.backups``, ``pc.restore_jobs``,
``pc.backup_schedules``, ``pc.inference``, ``pc.assistants``). Properties are
not checked, so a new resource property needs no allowlist entry. The
allowlist lives in ``pinecone_client_methods.txt``; adding a name needs an
explicit request and human code-owner approval.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from pinecone import AsyncPinecone, Pinecone
from pinecone.grpc import PineconeGRPC
from tests.unit.architecture._rules import RULES, enforce, where_member, where_text

RULE = RULES["1"]

ALLOWLIST = Path(__file__).with_name("pinecone_client_methods.txt")
CLASSES = (Pinecone, AsyncPinecone, PineconeGRPC)


def _allowed() -> dict[str, set[str]]:
    allowed: dict[str, set[str]] = {cls.__name__: set() for cls in CLASSES}
    for raw in ALLOWLIST.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            cls_name, name = (part.strip() for part in line.split(":", 1))
            allowed[cls_name].add(name)
        else:
            for names in allowed.values():
                names.add(line)
    return allowed


def _public_methods(cls: type) -> set[str]:
    names = set()
    for name in dir(cls):
        if name.startswith("_"):
            continue
        attr = inspect.getattr_static(cls, name)
        if isinstance(attr, property) or not callable(getattr(cls, name)):
            continue
        names.add(name)
    return names


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_no_new_top_level_methods(cls: type) -> None:
    unexpected = sorted(_public_methods(cls) - _allowed()[cls.__name__])
    enforce(
        RULE,
        [
            f"{where_member(cls, name)}  {cls.__name__}.{name} is a new top-level method"
            for name in unexpected
        ],
        change="move the operation under a resource property (pc.indexes, pc.collections, pc.backups, pc.restore_jobs, pc.backup_schedules, pc.inference, pc.assistants, or a new one), on every "
        "client in the same change, the way pc.backups.create() works",
        exemption="add the name to tests/unit/architecture/pinecone_client_methods.txt; that also needs human "
        "code-owner approval, and agents must not add names on their own",
    )


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_allowlist_has_no_stale_names(cls: type) -> None:
    enforce(
        RULE,
        stale=[
            f"{where_text(ALLOWLIST, rf'^({cls.__name__}: )?{name}$')}  lists {name}, which "
            f"{cls.__name__} no longer has"
            for name in sorted(_allowed()[cls.__name__] - _public_methods(cls))
        ],
    )
