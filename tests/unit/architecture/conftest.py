"""Every failed assertion in this directory reads as a design constraint.

A check that calls ``enforce`` already carries the full message. The hook below
adds it to any other failed assertion, so no test here can fail without it, and
labels everything that is not a failed assertion as an error in the checker.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

from tests.unit.architecture._rules import (
    REPO_ROOT,
    DesignViolationError,
    Rule,
    failure_message,
)

_TIMEOUT_PREFIX = "Timeout"


def _is_failed_assertion(error: BaseException) -> bool:
    if isinstance(error, pytest.fail.Exception):
        return not str(error).startswith(_TIMEOUT_PREFIX)
    return isinstance(error, AssertionError)


def _location(excinfo: pytest.ExceptionInfo[BaseException]) -> str:
    entry = excinfo.traceback[-1]
    path = Path(str(entry.path))
    shown = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path
    return f"{shown}:{entry.lineno + 1}"


def _summary(error: BaseException) -> str:
    lines = str(error).strip().splitlines()
    return lines[0] if lines else type(error).__name__


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if not report.failed or call.excinfo is None:
        return report
    error = call.excinfo.value
    rule = getattr(getattr(item, "module", None), "RULE", None)
    if isinstance(error, DesignViolationError):
        report.longrepr = str(error)
    elif _is_failed_assertion(error) and isinstance(rule, Rule):
        finding = f"{_location(call.excinfo)}  {_summary(error)}"
        report.longrepr = f"{report.longreprtext}\n\n{failure_message(rule, [finding])}"
    else:
        report.longrepr = (
            f"{report.longreprtext}\n\nCHECKER ERROR, not a design violation: this check stopped "
            "before it could judge the design. Fix the error above."
        )
    return report
