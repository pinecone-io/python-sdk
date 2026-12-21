"""Every failed assertion in this directory reads as a design constraint.

A check that calls ``enforce`` already carries the full message. The hooks below
add it to any other failed assertion, whether a test is running or pytest is
still importing the test module, so nothing here can fail without it. An import
cycle in the SDK is reported under rule S2, because it can stop the module that
checks for one from being collected. Everything else is labelled as an error in
the checker.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

from tests.unit.architecture._rules import (
    BREAK_THE_CYCLE,
    RULES,
    DesignViolationError,
    Rule,
    failure_message,
)

_TIMEOUT_PREFIX = "Timeout"


def _is_failed_assertion(error: BaseException) -> bool:
    if isinstance(error, pytest.fail.Exception):
        return not str(error).startswith(_TIMEOUT_PREFIX)
    return isinstance(error, AssertionError)


def _is_sdk_import_cycle(error: BaseException) -> bool:
    return (
        isinstance(error, (ImportError, AttributeError))
        and "partially initialized module 'pinecone" in str(error)
        and "circular import" in str(error)
    )


def _location(root: Path, error: BaseException, fallback: str) -> str:
    """``path:line`` of the innermost visible frame in the repository, or *fallback*."""
    excinfo = pytest.ExceptionInfo.from_exception(error)
    for entry in reversed(excinfo.traceback):
        path = Path(entry.path)
        installed = "site-packages" in path.parts
        if path.is_relative_to(root) and not installed and not entry.ishidden(excinfo):
            return f"{path.relative_to(root).as_posix()}:{entry.lineno + 1}"
    return fallback


def _summary(error: BaseException) -> str:
    lines = str(error).strip().splitlines()
    return lines[0] if lines else type(error).__name__


def _explained(
    details: str, error: BaseException, rule: object, *, root: Path, fallback: str
) -> str:
    """What pytest prints for *error*: the design message, or *details* labelled as a crash."""
    if isinstance(error, DesignViolationError):
        return str(error)
    if _is_sdk_import_cycle(error):
        finding = f"{_location(root, error, fallback)}  import cycle: {_summary(error)}"
        return f"{details}\n\n{failure_message(RULES['S2'], [finding], change=BREAK_THE_CYCLE)}"
    if _is_failed_assertion(error) and isinstance(rule, Rule):
        finding = f"{_location(root, error, fallback)}  {_summary(error)}"
        return f"{details}\n\n{failure_message(rule, [finding])}"
    return (
        f"{details}\n\nCHECKER ERROR, not a design violation: this check stopped "
        "before it could judge the design. Fix the error above."
    )


def _rule_when_collection_stopped(
    collector: pytest.Collector, excinfo: pytest.ExceptionInfo[BaseException]
) -> object:
    """The ``RULE`` of a module that failed to import, read from its own frame."""
    for entry in excinfo.traceback:
        if Path(entry.path) == collector.path:
            return entry.frame.f_globals.get("RULE")
    return None


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_make_collect_report(
    collector: pytest.Collector,
) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    report = yield
    if not report.failed:
        return report
    excinfo = vars(report)["call"].excinfo
    error = excinfo.value
    if isinstance(error, pytest.Collector.CollectError) and error.__cause__ is not None:
        error = error.__cause__
    report.longrepr = _explained(
        report.longreprtext,
        error,
        _rule_when_collection_stopped(collector, excinfo),
        root=collector.config.rootpath,
        fallback=f"{collector.nodeid}:1",
    )
    return report


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if not report.failed or call.excinfo is None:
        return report
    path_in_repo, line, _ = item.location
    report.longrepr = _explained(
        report.longreprtext,
        call.excinfo.value,
        getattr(getattr(item, "module", None), "RULE", None),
        root=item.config.rootpath,
        fallback=f"{path_in_repo}:{(line or 0) + 1}",
    )
    return report
