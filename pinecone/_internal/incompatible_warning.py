"""The once-per-resource-type warning for list responses with incompatible resources."""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Sized
from typing import Any

from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone.errors.exceptions import IncompatibleResourceWarning, PineconeValueError

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep

_RESOURCE_TYPES = ("indexes", "collections", "backups", "restore jobs", "backup schedules")

_warned: dict[str, tuple[Any, ...]] = {}


def incompatible_message(resource_type: str) -> str:
    """The fixed warning text for *resource_type*, such as ``"backups"``."""
    return (
        f"Some {resource_type} in this project use features that API version "
        f"{CONTROL_PLANE_API_VERSION} can't represent, so they are not included in "
        f"list results. The result's .incompatible attribute names them and the API "
        f"versions that can describe them. Upgrade the Pinecone SDK to work with "
        f"those that name a `minimum_api_version`."
    )


def warn_incompatible(resource_type: str, incompatible: Sized) -> None:
    """Warn once per process that a list response left out *resource_type*.

    Does nothing when *incompatible* is empty or this resource type was already
    reported under the current warning filters. Changing the filters re-arms
    it, as it does Python's own once-per-location warnings, so a caller who
    turns on ``simplefilter("error", IncompatibleResourceWarning)`` after a
    warning was shown still gets the exception, on every such list call.
    """
    if resource_type not in _RESOURCE_TYPES:  # sdk-lint: allow value-list - SDK code picks it
        raise PineconeValueError(f"unknown resource type {resource_type!r}")
    if not len(incompatible):
        return
    filters = tuple(warnings.filters)
    if _warned.get(resource_type) == filters:
        return
    warnings.warn(
        incompatible_message(resource_type),
        IncompatibleResourceWarning,
        stacklevel=_caller_stacklevel(),
    )
    _warned[resource_type] = filters


def _caller_stacklevel() -> int:
    frame = sys._getframe(1)
    level = 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    return level
