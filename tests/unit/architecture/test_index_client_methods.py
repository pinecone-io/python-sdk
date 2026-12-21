"""The index clients gain no new public top-level methods without review.

Namespace-alias operations first landed as flat methods on the index clients
and had to be reworked into ``index.namespace_aliases``. New operations belong
under a resource property (``index.documents``, ``index.namespaces``,
``index.namespace_aliases``). Properties are not checked, so a new resource
property needs no allowlist entry. The allowlist lives in
``index_client_methods.txt``; adding a name needs human code-owner approval.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from pinecone import AsyncIndex, Index
from pinecone.grpc import GrpcIndex

ALLOWLIST = Path(__file__).with_name("index_client_methods.txt")
CLASSES = (Index, AsyncIndex, GrpcIndex)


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
    assert not unexpected, (
        f"{cls.__name__} has new public top-level method(s): {', '.join(unexpected)}. "
        "New operations go under a resource property (index.documents, "
        "index.namespaces, index.namespace_aliases), and every index client "
        "(Index, AsyncIndex, GrpcIndex) should get the same surface. If a name "
        "truly belongs at the top level, add it to "
        "tests/unit/architecture/index_client_methods.txt; that needs human code-owner "
        "approval, and agents must not add names on their own."
    )


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_allowlist_has_no_stale_names(cls: type) -> None:
    stale = sorted(_allowed()[cls.__name__] - _public_methods(cls))
    assert not stale, (
        f"{cls.__name__} no longer has {', '.join(stale)}; "
        "remove the name(s) from tests/unit/architecture/index_client_methods.txt."
    )
