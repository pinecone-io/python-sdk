"""Tests that __dir__ includes lazily-loaded names before first access."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType

from tests.unit.architecture._rules import RULES, enforce, where_text

RULE = RULES["11"]


def _enforce_dir_lists(module: ModuleType, expected: Iterable[str]) -> None:
    listed = dir(module)
    at = where_text(Path(str(module.__file__)), r"^def __dir__\b")
    enforce(
        RULE,
        [
            f"{at}  dir({module.__name__}) does not list {name!r}"
            for name in sorted(expected)
            if name not in listed
        ],
        change=f"export the name through _LAZY_IMPORTS in {module.__name__}, and return those "
        "names from its __dir__, the way pinecone/models/__init__.py does",
    )


def _fresh_import(module_name: str) -> object:
    """Import a module after removing it (and sub-modules) from sys.modules."""
    to_remove = [k for k in sys.modules if k == module_name or k.startswith(module_name + ".")]
    saved = {k: sys.modules.pop(k) for k in to_remove}
    try:
        return importlib.import_module(module_name)
    finally:
        # Restore so other tests aren't affected
        sys.modules.update(saved)


def test_pinecone_dir_includes_lazy_names() -> None:
    """dir(pinecone) should list lazy-loaded classes even before they are accessed."""
    import pinecone

    lazy_names = {
        "Pinecone",
        "AsyncPinecone",
        "Index",
        "AsyncIndex",
        "IndexModel",
        "IndexList",
        "CollectionModel",
        "CollectionList",
        "ServerlessSpec",
        "PodSpec",
        "QueryResponse",
    }
    _enforce_dir_lists(pinecone, lazy_names)


def test_pinecone_dir_includes_eagerly_loaded() -> None:
    """dir(pinecone) should also include eagerly-loaded names."""
    import pinecone

    eager_names = {
        "PineconeConfig",
        "ApiError",
        "PineconeError",
        "Metric",
        "CloudProvider",
        "__version__",
    }
    _enforce_dir_lists(pinecone, eager_names)


def test_indexes_subpackage_dir() -> None:
    from pinecone.models import indexes

    expected = {"IndexModel", "IndexStatus", "IndexList", "ServerlessSpec", "PodSpec", "ByocSpec"}
    _enforce_dir_lists(indexes, expected)


def test_vectors_subpackage_dir() -> None:
    from pinecone.models import vectors

    expected = {
        "SparseValues",
        "Usage",
        "Vector",
        "ScoredVector",
        "UpsertResponse",
        "QueryResponse",
        "FetchResponse",
        "NamespaceSummary",
        "DescribeIndexStatsResponse",
        "ListItem",
        "ListResponse",
        "Pagination",
        "UpdateResponse",
    }
    _enforce_dir_lists(vectors, expected)


def test_collections_subpackage_dir() -> None:
    from pinecone.models import collections

    expected = {"CollectionModel", "CollectionList"}
    _enforce_dir_lists(collections, expected)
