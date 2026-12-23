"""Fail when ``exception_contracts.txt`` no longer matches what the SDK raises."""

from __future__ import annotations

import functools
import importlib.util
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

from pinecone._internal.keyword_only import keyword_only_methods
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "api_compat" / "exception_contracts.py"

_spec = importlib.util.spec_from_file_location("exception_contracts", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod: Any = importlib.util.module_from_spec(_spec)
sys.modules["exception_contracts"] = mod
_spec.loader.exec_module(mod)

TYPE_ERROR_MRO = "PineconeTypeError > PineconeError > TypeError > Exception"
VALUE_ERROR_MRO = "PineconeValueError > PineconeError > ValueError > Exception"


def drift_message(recorded: str, current: str) -> str | None:
    """Return the failure message for two contract texts, or ``None`` when they agree."""
    changes = mod.drift(recorded, current)
    if not changes:
        return None
    return "\n".join(
        [
            f"{mod.CONTRACTS_PATH.relative_to(REPO_ROOT)} is out of date. "
            "A positional call to these methods now raises something else:",
            *(f"  {change}" for change in changes),
            "If the change is intended, regenerate the file and commit it:",
            f"  {mod.REGENERATE_COMMAND}",
        ]
    )


def test_contract_file_matches_what_the_sdk_raises() -> None:
    current = mod.render(mod.collect())
    recorded = mod.CONTRACTS_PATH.read_text(encoding="utf-8")

    assert current, "the probe found no keyword-only methods to call"
    message = drift_message(recorded, current)
    assert message is None, message


def test_a_changed_exception_names_the_method_and_the_regenerate_command() -> None:
    recorded = mod.CONTRACTS_PATH.read_text(encoding="utf-8")
    contracts = mod.parse(recorded)
    method = next(name for name, outcome in sorted(contracts.items()) if outcome == TYPE_ERROR_MRO)
    contracts[method] = VALUE_ERROR_MRO

    message = drift_message(recorded, mod.render(contracts))

    assert message is not None
    assert f"changed  {method}: {TYPE_ERROR_MRO} -> {VALUE_ERROR_MRO}" in message
    assert mod.REGENERATE_COMMAND in message
    assert sum(line.startswith("  changed") for line in message.splitlines()) == 1


def _passes_through(func: Any) -> Any:
    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        return None

    return wrapper


def _runs_body(func: Any) -> Any:
    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        return self.missing_attribute

    return wrapper


def _runs_async_body(func: Any) -> Any:
    @functools.wraps(func)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        return self.missing_attribute

    return wrapper


def _runs_generator_body(func: Any) -> Any:
    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        yield self.missing_attribute

    return wrapper


def _runs_async_generator_body(func: Any) -> Any:
    @functools.wraps(func)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        yield self.missing_attribute

    return wrapper


def _yields_nothing(func: Any) -> Any:
    @functools.wraps(func)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        return
        yield

    return wrapper


@keyword_only_methods
class _Guarded:
    def sync_method(self, *, name: str) -> str:
        return name

    async def async_method(self, *, name: str) -> str:
        return name


@keyword_only_methods(raises=PineconeValueError)
class _GuardedWithValueError:
    def sync_method(self, *, name: str) -> str:
        return name


class _Unguarded:
    def bare(self, *, name: str) -> str:
        return name

    @_passes_through
    def swallows(self, *, name: str) -> str:
        return name

    @_runs_body
    def reaches_body(self, *, name: str) -> str:
        return name

    @_runs_async_body
    async def reaches_async_body(self, *, name: str) -> str:
        return name

    @_runs_generator_body
    def reaches_generator_body(self, *, name: str) -> str:
        return name

    @_runs_async_generator_body
    def reaches_async_generator_body(self, *, name: str) -> str:
        return name

    @_yields_nothing
    def yields_nothing(self, *, name: str) -> str:
        return name

    def takes_positional(self, name: str) -> str:
        return name

    def takes_nothing(self) -> None:
        return None

    def _private(self, *, name: str) -> str:
        return name


def _outcomes(cls: type) -> dict[str, str]:
    return {key.rsplit(".", 1)[1]: value for key, value in mod.probe_class(cls).items()}


def test_an_error_from_the_guard_records_only_its_mro() -> None:
    assert _outcomes(_Guarded) == {"sync_method": TYPE_ERROR_MRO, "async_method": TYPE_ERROR_MRO}
    assert _outcomes(_GuardedWithValueError) == {"sync_method": VALUE_ERROR_MRO}
    assert issubclass(PineconeTypeError, TypeError)


def test_an_outcome_the_guard_did_not_produce_is_recorded_as_such() -> None:
    assert _outcomes(_Unguarded) == {
        "bare": "TypeError > Exception [argument binding]",
        "swallows": "nothing raised",
        "reaches_body": "AttributeError > Exception [method body]",
        "reaches_async_body": "AttributeError > Exception [method body]",
        "reaches_generator_body": "AttributeError > Exception [method body]",
        "reaches_async_generator_body": "AttributeError > Exception [method body]",
        "yields_nothing": "nothing raised",
    }


def test_each_line_is_keyed_by_module_class_and_method() -> None:
    (key,) = mod.probe_class(_GuardedWithValueError)

    assert key == f"{__name__}._GuardedWithValueError.sync_method"
    assert mod.parse(mod.render({key: VALUE_ERROR_MRO})) == {key: VALUE_ERROR_MRO}
