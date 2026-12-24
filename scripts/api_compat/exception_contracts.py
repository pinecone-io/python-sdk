#!/usr/bin/env python3
"""Write ``tests/unit/compat/exception_contracts.txt``, the exception each public method raises.

No signature diff sees a change in the exception a method raises for a misuse, yet
every ``except`` clause naming the old class depends on it.

The probe is a positional call. Each public keyword-only method in ``pinecone``
(gRPC and ``_legacy`` skipped) is called with one positional argument on
``object.__new__(cls)``. The guard in ``pinecone/_internal/keyword_only.py`` raises
before the method body runs, so nothing reaches the network.

Each line is ``<module>.<Class>.<method> :: <outcome>``, sorted. The outcome is the
raised class's MRO up to ``Exception``, joined by `` > ``. When the guard did not
raise it, a tag follows: ``[argument binding]`` (Python's own error, before the
method ran) or ``[method body]`` (the method ran). A method that raised nothing
reads ``nothing raised``.

Regenerate the file with ``uv run python scripts/api_compat/exception_contracts.py``.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import pkgutil
import sys
from pathlib import Path
from types import TracebackType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_PATH = REPO_ROOT / "tests" / "unit" / "compat" / "exception_contracts.txt"
REGENERATE_COMMAND = "uv run python scripts/api_compat/exception_contracts.py"

SKIPPED_MODULE_PARTS = frozenset({"grpc", "_grpc", "_legacy"})
GUARD_MODULE = "pinecone._internal.keyword_only"
SEPARATOR = " :: "
NOTHING_RAISED = "nothing raised"
ARGUMENT_BINDING = "[argument binding]"
METHOD_BODY = "[method body]"
_PROBE_ARGUMENT = "positional"
_UNIVERSAL_BASES = (BaseException, object)


def _takes_only_keywords(func: Any) -> bool:
    try:
        params = list(inspect.signature(inspect.unwrap(func)).parameters.values())[1:]
    except (TypeError, ValueError):
        return False
    return bool(params) and all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params)


async def _first_item(iterator: Any) -> Any:
    return await iterator.__anext__()


def _drive(result: Any) -> None:
    if inspect.iscoroutine(result):
        asyncio.run(result)
    elif inspect.isasyncgen(result):
        asyncio.run(_first_item(result))
    elif inspect.isgenerator(result):
        next(result)


def _last_frame_module(tb: TracebackType | None) -> str | None:
    last = None
    while tb is not None:
        last = tb
        tb = tb.tb_next
    return None if last is None else last.tb_frame.f_globals.get("__name__")


def _mro(exc: BaseException) -> str:
    return " > ".join(c.__name__ for c in type(exc).__mro__ if c not in _UNIVERSAL_BASES)


def probe_method(cls: type, func: Any) -> str:
    """Call *func* on a bare *cls* with one positional argument and describe what it raised."""
    try:
        result = func(object.__new__(cls), _PROBE_ARGUMENT)
    except BaseException as exc:
        return _describe(exc, exc.__traceback__.tb_next if exc.__traceback__ else None)
    try:
        _drive(result)
    except (StopIteration, StopAsyncIteration):
        return NOTHING_RAISED
    except BaseException as exc:
        return _describe(exc, exc.__traceback__)
    return NOTHING_RAISED


def _describe(exc: BaseException, tb: TracebackType | None) -> str:
    origin = _last_frame_module(tb)
    if origin == GUARD_MODULE:
        return _mro(exc)
    if origin is None:
        return f"{_mro(exc)} {ARGUMENT_BINDING}"
    return f"{_mro(exc)} {METHOD_BODY}"


def probe_class(cls: type) -> dict[str, str]:
    """Return the outcome of the positional probe for each probed method defined on *cls*."""
    contracts: dict[str, str] = {}
    for name, member in vars(cls).items():
        if name.startswith("_") or not inspect.isfunction(member):
            continue
        if not _takes_only_keywords(member):
            continue
        contracts[f"{cls.__module__}.{cls.__qualname__}.{name}"] = probe_method(cls, member)
    return contracts


def public_classes() -> list[type]:
    """Return every public class defined in a probed ``pinecone`` module."""
    import pinecone

    classes: list[type] = []
    for info in pkgutil.walk_packages(pinecone.__path__, "pinecone."):
        if SKIPPED_MODULE_PARTS.intersection(info.name.split(".")):
            continue
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            if name.startswith("_") or not inspect.isclass(obj):
                continue
            if obj.__module__ == info.name:
                classes.append(obj)
    return classes


def collect() -> dict[str, str]:
    """Probe every public class and return ``{method: outcome}``."""
    contracts: dict[str, str] = {}
    for cls in public_classes():
        contracts.update(probe_class(cls))
    return contracts


def render(contracts: dict[str, str]) -> str:
    """Return the contract file's text for *contracts*."""
    return "".join(f"{method}{SEPARATOR}{contracts[method]}\n" for method in sorted(contracts))


def parse(text: str) -> dict[str, str]:
    """Return ``{method: outcome}`` from the contract file's text."""
    contracts: dict[str, str] = {}
    for line in text.splitlines():
        if line:
            method, _, outcome = line.partition(SEPARATOR)
            contracts[method] = outcome
    return contracts


def drift(recorded: str, current: str) -> list[str]:
    """Describe each method whose outcome differs between two contract texts."""
    old, new = parse(recorded), parse(current)
    lines: list[str] = []
    for method in sorted(old.keys() | new.keys()):
        before, after = old.get(method), new.get(method)
        if before == after:
            continue
        if before is None:
            lines.append(f"added    {method}: {after}")
        elif after is None:
            lines.append(f"removed  {method}: {before}")
        else:
            lines.append(f"changed  {method}: {before} -> {after}")
    return lines


def main() -> int:
    CONTRACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    contracts = collect()
    CONTRACTS_PATH.write_text(render(contracts), encoding="utf-8")
    print(f"Wrote {len(contracts)} methods to {CONTRACTS_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
