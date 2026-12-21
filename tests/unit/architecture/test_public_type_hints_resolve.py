"""Annotations on the schema builder and documents surface resolve at runtime."""

from __future__ import annotations

import inspect
import typing

import pytest

from pinecone.async_client.documents import AsyncDocuments
from pinecone.client.documents import Documents
from pinecone.schema_builder import SchemaBuilder
from tests.unit.architecture._child import findings_from
from tests.unit.architecture._rules import (
    RULES,
    DesignViolationError,
    enforce,
    failure_message,
    where,
)

RULE = RULES["S2"]

_CLASSES = [SchemaBuilder, Documents, AsyncDocuments]


def _public_callables() -> list[tuple[str, typing.Any]]:
    found = []
    for cls in _CLASSES:
        for name, member in inspect.getmembers(cls, callable):
            if name.startswith("_") or not inspect.isfunction(member):
                continue
            found.append((f"{cls.__name__}.{name}", member))
    return found


def _resolved_hints(label: str, func: typing.Any) -> dict[str, typing.Any]:
    try:
        return typing.get_type_hints(func)
    except Exception as exc:
        broken_source_file = isinstance(exc, SyntaxError) and exc.filename
        if broken_source_file:
            raise
        finding = f"{where(func)}  {label}: {exc}"
        raise DesignViolationError(failure_message(RULE, [finding])) from exc


@pytest.mark.parametrize(
    ("label", "func"), _public_callables(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_get_type_hints_resolves(label: str, func: typing.Any) -> None:
    _resolved_hints(label, func)


@pytest.mark.parametrize("annotation", ["typing.Missing", "Missing", "not an expression"])
def test_an_annotation_that_does_not_resolve_is_reported(annotation: str) -> None:
    def broken(value: typing.Any) -> None: ...

    broken.__annotations__["value"] = annotation
    with pytest.raises(DesignViolationError, match="broken: "):
        _resolved_hints("broken", broken)


def test_add_string_field_embed_hints_name_the_config_classes() -> None:
    from pinecone.models.indexes.schema import FieldEmbedConfig, FieldSparseEmbedConfig

    func = SchemaBuilder.add_string_field
    hints = _resolved_hints("SchemaBuilder.add_string_field", func)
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
        change="break the import cycle: move one import under `if TYPE_CHECKING:` or into the "
        "function that needs it, the way pinecone/_internal/indexes_helpers.py imports IndexModel",
    )
