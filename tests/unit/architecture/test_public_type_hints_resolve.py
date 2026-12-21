"""Annotations on the schema builder and documents surface resolve at runtime.

The SDK is imported inside the tests, so that an import cycle fails the check
for one and does not stop this module from being collected.
"""

from __future__ import annotations

import importlib
import inspect
import typing

import pytest

from tests.unit.architecture._child import findings_from
from tests.unit.architecture._rules import BREAK_THE_CYCLE, RULES, enforce, where

RULE = RULES["S2"]

_CLASSES = [
    ("pinecone.schema_builder", "SchemaBuilder"),
    ("pinecone.client.documents", "Documents"),
    ("pinecone.async_client.documents", "AsyncDocuments"),
]


def _unresolved(label: str, func: typing.Any) -> list[str]:
    try:
        typing.get_type_hints(func)
    except Exception as exc:
        broken_source_file = isinstance(exc, SyntaxError) and exc.filename
        if broken_source_file:
            raise
        return [f"{where(func)}  {label}: {exc}"]
    return []


@pytest.mark.parametrize(("module", "name"), _CLASSES)
def test_get_type_hints_resolves(module: str, name: str) -> None:
    cls = getattr(importlib.import_module(module), name)
    methods = [
        (f"{name}.{attribute}", member)
        for attribute, member in inspect.getmembers(cls, inspect.isfunction)
        if not attribute.startswith("_")
    ]
    assert methods
    enforce(RULE, [line for label, func in methods for line in _unresolved(label, func)])


@pytest.mark.parametrize("annotation", ["typing.Missing", "Missing", "not an expression"])
def test_an_annotation_that_does_not_resolve_is_reported(annotation: str) -> None:
    def broken(value: typing.Any) -> None: ...

    broken.__annotations__["value"] = annotation
    [finding] = _unresolved("broken", broken)
    assert finding.startswith(f"{where(broken)}  broken: ")


def test_add_string_field_embed_hints_name_the_config_classes() -> None:
    from pinecone.models.indexes.schema import FieldEmbedConfig, FieldSparseEmbedConfig
    from pinecone.schema_builder import SchemaBuilder

    func = SchemaBuilder.add_string_field
    enforce(RULE, _unresolved("SchemaBuilder.add_string_field", func))
    hints = typing.get_type_hints(func)
    expected = {"embed": FieldEmbedConfig, "sparse_embed": FieldSparseEmbedConfig}
    enforce(
        RULE,
        [
            f"{where(func)}  the hint of {name} does not name {config.__name__}"
            for name, config in expected.items()
            if config not in typing.get_args(hints.get(name))
        ],
        change="name the config class in the annotation of the parameter that takes it, the "
        "way _embed_aspect in pinecone/schema_builder.py does",
    )


_IMPORT_ALONE = """
    from tests.unit.architecture._child import raised_at

    try:
        import pinecone.schema_builder
    except (ImportError, AttributeError) as exc:
        if "circular import" not in str(exc):
            raise
        print(f"{raised_at(exc)}  import cycle: {exc}")
"""


def test_schema_builder_imports_standalone_without_a_cycle() -> None:
    enforce(
        RULE,
        findings_from(_IMPORT_ALONE),
        change=BREAK_THE_CYCLE,
    )
