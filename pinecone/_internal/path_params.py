"""Encoding for caller-supplied values placed in a request path."""

from __future__ import annotations

from urllib.parse import quote


def encode_path_param(value: object) -> str:
    """Percent-encode *value* so that it fills exactly one path segment.

    ``format`` rather than ``str``: they differ for a ``str`` enum member on
    Python 3.10, and the value has to read the same as it would in an f-string.
    """
    return quote(format(value), safe="")
