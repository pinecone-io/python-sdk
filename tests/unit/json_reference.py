"""A slow, independent standard-library reference for request bodies.

Built on the standard library, so a test can check the SDK's encoder without
trusting it. Covers bodies made of ``dict`` (``str`` keys), ``list``, ``tuple``,
``str``, ``int``, ``float``, ``bool`` and ``None``: compact separators, keys in
insertion order, non-ASCII written as UTF-8, NaN and infinity written as
``null``. A float is written with the shortest digits that read back to it, in
positional notation when its decimal exponent is in [-5, 15] (``0.00001``,
``1000000000000000.0``) and in scientific notation otherwise (``1.2e-7``,
``1e+16``).

Its output always parses to the same values the request encoder's does. The
bytes match exactly for ordinary bodies, whose floats all have a decimal
exponent below 16; above that the encoder may spell the exponent differently
(``1e16``), so compare such bodies by parsed value.
"""

from __future__ import annotations

import json
import math
from typing import Any


def reference_dumps(value: Any) -> bytes:
    """Return *value* as compact JSON bytes in the reference spelling."""
    return _write(value).encode()


def format_float(value: float) -> str:
    """Return *value* in the reference spelling of a float."""
    if not math.isfinite(value):
        return "null"
    text = repr(value)
    if text in ("0.0", "-0.0"):
        return text
    sign = "-" if text.startswith("-") else ""
    mantissa, _, exponent = text.lstrip("-").partition("e")
    whole, _, fraction = mantissa.partition(".")
    power = int(exponent) if exponent else 0
    if whole != "0":
        lead = power + len(whole) - 1
    else:
        lead = power - (len(fraction) - len(fraction.lstrip("0"))) - 1
    digits = (whole + fraction).lstrip("0").rstrip("0") or "0"
    if -5 <= lead < 16:
        if lead >= 0:
            integer = digits[: lead + 1].ljust(lead + 1, "0")
            decimals = digits[lead + 1 :] or "0"
        else:
            integer = "0"
            decimals = "0" * (-lead - 1) + digits
        return f"{sign}{integer}.{decimals}"
    significand = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    return f"{sign}{significand}e{'+' if lead > 0 else '-'}{abs(lead)}"


def _write(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, float):
        return format_float(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        items = (
            f"{json.dumps(key, ensure_ascii=False)}:{_write(item)}" for key, item in value.items()
        )
        return "{" + ",".join(items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_write(item) for item in value) + "]"
    raise TypeError(f"reference_dumps does not cover {type(value).__name__}")
