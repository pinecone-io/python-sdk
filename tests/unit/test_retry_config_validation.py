"""RetryConfig refuses settings it cannot use, with Pinecone errors, when it is built."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from typing import Any

import pytest

from pinecone import PineconeTypeError, PineconeValueError
from pinecone._internal.config import RetryConfig

NAN = float("nan")
INF = float("inf")

TYPE_ERRORS: list[dict[str, Any]] = [
    {"max_retries": 1.5},
    {"max_retries": NAN},
    {"max_retries": "3"},
    {"max_retries": True},
    {"backoff_factor": "0.5"},
    {"backoff_factor": None},
    {"max_wait": "60"},
    {"retryable_status_codes": 503},
    {"retryable_status_codes": "503"},
    {"retryable_status_codes": frozenset({"503"})},
    {"retryable_status_codes": frozenset({503.0})},
    {"on_throttle": "log"},
]

VALUE_ERRORS: list[dict[str, Any]] = [
    {"max_retries": -1},
    {"backoff_factor": -0.1},
    {"backoff_factor": NAN},
    {"backoff_factor": INF},
    {"max_wait": -1.0},
    {"max_wait": NAN},
    {"max_wait": INF},
    {"retryable_status_codes": frozenset({99})},
    {"retryable_status_codes": frozenset({600})},
]


@pytest.mark.parametrize("kwargs", TYPE_ERRORS, ids=repr)
def test_wrong_type_raises_pinecone_type_error(kwargs: dict[str, Any]) -> None:
    name = next(iter(kwargs))
    with pytest.raises(PineconeTypeError, match=name):
        RetryConfig(**kwargs)


@pytest.mark.parametrize("kwargs", VALUE_ERRORS, ids=repr)
def test_unusable_value_raises_pinecone_value_error(kwargs: dict[str, Any]) -> None:
    name = next(iter(kwargs))
    with pytest.raises(PineconeValueError, match=name):
        RetryConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"max_retries": 0, "backoff_factor": 0, "max_wait": 0},
        {"max_retries": 5, "backoff_factor": 2.0, "max_wait": 0.01},
        {"retryable_status_codes": frozenset()},
        {"on_throttle": print},
    ],
    ids=repr,
)
def test_usable_settings_are_accepted(kwargs: dict[str, Any]) -> None:
    config = RetryConfig(**kwargs)
    for name, value in kwargs.items():
        assert getattr(config, name) == value


@pytest.mark.parametrize("codes", [{429, 503}, [429, 503], (429, 503)], ids=repr)
def test_status_codes_given_as_any_collection_are_kept_as_a_frozenset(codes: Any) -> None:
    config = RetryConfig(retryable_status_codes=codes)
    assert config.retryable_status_codes == frozenset({429, 503})
    assert isinstance(config.retryable_status_codes, frozenset)


@pytest.mark.parametrize("name", ["backoff_factor", "max_wait"])
def test_int_too_large_for_a_float_raises_pinecone_value_error(name: str) -> None:
    kwargs: dict[str, Any] = {name: 10**400}
    with pytest.raises(PineconeValueError, match=name):
        RetryConfig(**kwargs)


def test_numpy_scalars_are_accepted_and_stored_as_builtins() -> None:
    np: Any = pytest.importorskip("numpy")
    codes: Any = [np.int64(503), np.int32(429)]
    config = RetryConfig(
        max_retries=np.int64(3),
        backoff_factor=np.float32(0.5),
        max_wait=np.int64(10),
        retryable_status_codes=codes,
    )
    assert config.max_retries == 3
    assert type(config.max_retries) is int
    assert config.backoff_factor == 0.5
    assert type(config.backoff_factor) is float
    assert config.max_wait == 10.0
    assert type(config.max_wait) is float
    assert config.retryable_status_codes == frozenset({503, 429})
    assert all(type(code) is int for code in config.retryable_status_codes)


def test_numpy_bool_is_refused() -> None:
    np = pytest.importorskip("numpy")
    with pytest.raises(PineconeTypeError, match="max_retries"):
        RetryConfig(max_retries=np.bool_(True))


def test_retry_config_works_when_numpy_cannot_be_imported() -> None:
    script = textwrap.dedent(
        """
        import sys
        sys.modules["numpy"] = None
        from pinecone import PineconeValueError
        from pinecone._internal.config import RetryConfig
        config = RetryConfig(max_retries=2, backoff_factor=1, retryable_status_codes=[503])
        assert config.max_retries == 2 and config.backoff_factor == 1.0
        try:
            RetryConfig(max_wait=10**400)
        except PineconeValueError:
            pass
        else:
            raise AssertionError("expected PineconeValueError")
        assert "numpy" not in sys.modules or sys.modules["numpy"] is None
        """
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, sys.executable is trusted
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
