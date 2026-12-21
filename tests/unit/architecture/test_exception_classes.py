"""Every exception class the SDK defines is a ``PineconeError`` that survives pickling.

``except PineconeError`` is the documented way to catch every SDK failure, so a class
outside the hierarchy escapes it. An exception that cannot be pickled is lost when the
call runs in a process pool. ``test_library_raises_pinecone_errors.py`` holds the other
half of the rule: which class a ``raise`` may name.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from pinecone import PineconeError, PineconeValueError
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce, where
from tests.unit.architecture._subjects import classes_defined_in, package_modules
from tests.unit.errors.exception_examples import EXAMPLES

RULE = RULES["7"]

EXEMPT = {
    "JSONDecodeError": "internal; each decoder catches it and raises ResponseParsingError or "
    "falls back to the raw text",
    "JSONEncodeError": "internal; _encode_json in http_client.py and to_json in document.py "
    "convert it to PineconeTypeError or PineconeValueError",
}


def exception_classes(classes: Iterable[type]) -> list[type[BaseException]]:
    return [
        cls for cls in classes if issubclass(cls, BaseException) and not issubclass(cls, Warning)
    ]


def outside_the_hierarchy(classes: Iterable[type[BaseException]]) -> list[tuple[str, str]]:
    return [
        (cls.__name__, f"{where(cls)}  {cls.__name__} is not a PineconeError")
        for cls in classes
        if not issubclass(cls, PineconeError)
    ]


def _attributes(error: BaseException) -> dict[str, str]:
    return {name: repr(value) for name, value in vars(error).items()}


def pickling_problem(error: BaseException) -> str | None:
    """What a pickle round trip changes about *error*, if anything."""
    try:
        restored: Any = pickle.loads(pickle.dumps(error))  # noqa: S301
    except Exception as exc:
        return f"cannot be pickled: {exc!r}"
    if type(restored) is not type(error):
        return f"comes back as {type(restored).__name__}"
    if (str(restored), restored.args) != (str(error), error.args):
        return f"comes back with the message {str(restored)!r} instead of {str(error)!r}"
    if _attributes(restored) != _attributes(error):
        return f"comes back with the attributes {_attributes(restored)}"
    return None


def test_every_exception_class_is_a_pinecone_error() -> None:
    classes = exception_classes(classes_defined_in(package_modules()))
    assert len(classes) >= 24
    violations, stale = without_listed(
        f"{Path(__file__).relative_to(REPO_ROOT).as_posix()} EXEMPT",
        EXEMPT,
        outside_the_hierarchy(classes),
    )
    enforce(
        RULE,
        violations,
        change="subclass an existing PineconeError class, adding the builtin as a second base "
        "if callers may catch it, the way PineconeValueError does",
        exemption="add the class and a reason to EXEMPT in this file",
        stale=stale,
    )


def test_every_exception_class_survives_pickling() -> None:
    examples: dict[type, PineconeError] = {type(error): error for error in EXAMPLES}
    problems = []
    for cls in exception_classes(classes_defined_in(package_modules())):
        if cls.__name__ in EXEMPT:
            continue
        error = examples.get(cls)
        problem = "has no example to pickle" if error is None else pickling_problem(error)
        if problem is not None:
            problems.append(f"{where(cls)}  {cls.__name__} {problem}")
    enforce(
        RULE,
        problems,
        change="pass the finished message to super().__init__ and set any other attribute on "
        "self, the way ApiError does; for a new class, add an example to "
        "tests/unit/errors/exception_examples.py, which needs no request",
    )


class _OutsideError(ValueError):
    """Not a PineconeError, and rebuilt from its message as if that were the argument."""

    def __init__(self, top_k: int) -> None:
        super().__init__(f"Invalid top_k value {top_k}.")


class _LosesItsAttributeError(PineconeValueError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.namespace = "movies"

    def __reduce__(self) -> tuple[Any, ...]:
        return (PineconeValueError.__new__, (type(self), *self.args), {"message": self.message})


class _NotPicklableError(PineconeValueError):
    def __reduce__(self) -> tuple[Any, ...]:
        raise TypeError("no")


class _FineWarning(UserWarning):
    pass


def test_check_flags_a_class_outside_the_hierarchy() -> None:
    classes = exception_classes([_OutsideError, _LosesItsAttributeError, _FineWarning, int])
    assert [name for name, _ in outside_the_hierarchy(classes)] == ["_OutsideError"]


@pytest.mark.parametrize(
    ("error", "problem"),
    [
        (_OutsideError(0), "comes back with the message"),
        (_LosesItsAttributeError("bad"), "comes back with the attributes"),
        (_NotPicklableError("bad"), "cannot be pickled"),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else "",
)
def test_check_flags_each_pickling_problem(error: Exception, problem: str) -> None:
    assert problem in (pickling_problem(error) or "")


def test_check_accepts_a_class_that_survives() -> None:
    assert pickling_problem(PineconeValueError("bad", "fields.vector")) is None
