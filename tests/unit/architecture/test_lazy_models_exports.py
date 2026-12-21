"""Tests for lazy __getattr__ and __dir__ in pinecone.models sub-packages."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest

from tests.unit.architecture._rules import RULES, enforce, where_text

RULE = RULES["11"]


def _at(module: ModuleType, pattern: str) -> str:
    return where_text(Path(str(module.__file__)), pattern)


def _is_lost_export(error: AttributeError | ImportError, name: str) -> bool:
    """Whether *error* says the export is gone, rather than that its module crashed."""
    if isinstance(error, ImportError):
        return (error.name or "").split(".")[0] == "pinecone"
    return error.name == name


@pytest.mark.parametrize(
    "module_path, known_attr, expected_origin",
    [
        ("pinecone.models.vectors", "Vector", "pinecone.models.vectors.vector"),
        ("pinecone.models.vectors", "SparseValues", "pinecone.models.vectors.sparse"),
        ("pinecone.models.indexes", "IndexModel", "pinecone.models.indexes.index"),
        ("pinecone.models.indexes", "ServerlessSpec", "pinecone.models.indexes.specs"),
        ("pinecone.models", "BatchError", "pinecone.models.batch"),
    ],
)
def test_lazy_models_getattr_returns_class_from_expected_submodule(
    module_path: str, known_attr: str, expected_origin: str
) -> None:
    mod = importlib.import_module(module_path)
    try:
        obj = getattr(mod, known_attr)
    except (AttributeError, ImportError) as exc:
        if not _is_lost_export(exc, known_attr):
            raise
        outcome = f"cannot be loaded: {exc}"
    else:
        found = (getattr(obj, "__module__", None), getattr(obj, "__name__", None))
        if found == (expected_origin, known_attr):
            return
        outcome = f"is {obj!r}, not the class from {expected_origin}"
    enforce(
        RULE,
        [f"{_at(mod, r'^_LAZY_IMPORTS')}  {module_path}.{known_attr} {outcome}"],
        change=f"map {known_attr} to the module that defines it in _LAZY_IMPORTS, the way "
        "pinecone/models/__init__.py does",
    )


@pytest.mark.parametrize(
    "module_path",
    [
        "pinecone.models.vectors",
        "pinecone.models.indexes",
        "pinecone.models",
    ],
)
def test_lazy_models_getattr_unknown_raises_attribute_error(
    module_path: str,
) -> None:
    mod = importlib.import_module(module_path)
    try:
        outcome = f"returns {mod.NotAReal!r}"
    except Exception as exc:
        if isinstance(exc, AttributeError) and "has no attribute 'NotAReal'" in str(exc):
            return
        outcome = f"raises {type(exc).__name__}: {exc}"
    enforce(
        RULE,
        [f"{_at(mod, r'^def __getattr__')}  {module_path}.NotAReal {outcome}"],
        change="end the module's __getattr__ with an AttributeError that names the attribute, "
        "the way pinecone/models/__init__.py does",
    )


@pytest.mark.parametrize(
    "module_path",
    [
        "pinecone.models.vectors",
        "pinecone.models.indexes",
        "pinecone.models",
    ],
)
def test_lazy_models_dir_includes_lazy_names(module_path: str) -> None:
    mod = importlib.import_module(module_path)
    lazy_names = set(getattr(mod, "_LAZY_IMPORTS", ()))
    found = [
        f"{_at(mod, r'^def __dir__')}  dir({module_path}) does not list {name!r}"
        for name in sorted(lazy_names - set(dir(mod)))
    ]
    if not lazy_names:
        found.append(f"{_at(mod, r'^_LAZY_IMPORTS')}  {module_path} exports nothing lazily")
    enforce(
        RULE,
        found,
        change="list the exports in _LAZY_IMPORTS and return them from the module's __dir__, the way "
        "pinecone/models/__init__.py does",
    )
