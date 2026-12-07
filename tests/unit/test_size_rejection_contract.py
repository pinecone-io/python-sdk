"""The size rejections the server sends, as the SDK must recognise them.

Batched upserts halve a batch the server rejects as too large. A 413 always
counts; a 400 counts only when its message is a size rejection, so the
templates below are the server's own wording, rendered the way it renders
them. If the server rewords one, update it here: these tests are the
contract, and they fail before the SDK silently stops splitting.

What the SDK observes:

- Vector upsert, REST and gRPC: an over-size request gets HTTP 400 on REST
  and ``INVALID_ARGUMENT`` on gRPC, with "Request size {actual}MB exceeds the
  maximum supported size of {max}MB. Split the upsert into smaller
  batches." ``actual`` is the request size in whole MiB, rounded down.
- Documents upsert and update: an over-size request gets 413 with "Total
  {operation} request size exceeds the maximum limit of {limit} megabytes."
  Older servers sent the same text as a 400, which is why the SDK also
  matches it on a 400.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pinecone._internal.bulk.split import _is_payload_too_large
from pinecone._internal.http_client import _raise_for_status
from pinecone.errors.exceptions import ApiError


def _vector_upsert_too_large(actual: int, max_mb: int) -> str:
    # "Request size {actual}MB exceeds the maximum supported size of {max}MB.
    #  Split the upsert into smaller batches."
    return (
        f"Request size {actual}MB exceeds the maximum supported size of {max_mb}MB. "
        "Split the upsert into smaller batches."
    )


def _documents_too_large(operation: str, limit_mb: int, counts_derived: bool) -> str:
    # "Total {operation} request size exceeds the maximum limit of {limit_mb} megabytes.
    #  {counted} Split the documents across smaller requests."
    counted = (
        " The size includes the vectors this index derives from embedded text."
        if counts_derived
        else ""
    )
    return (
        f"Total {operation} request size exceeds the maximum limit of {limit_mb} megabytes."
        f"{counted} Split the documents across smaller requests."
    )


# Other 400s the vector upsert route sends. None of them is about the
# request's size, so none may trigger a split.
_UNRELATED_400S = (
    "Number of provided vectors: 1001 exceeds the maximum amount per request: 1000",
    "Sparse vector size 3000 exceeds the maximum size of 2048",
    "No vectors provided for upsert request",
    "Vector dimension 2 does not match the dimension of the index 3",
    "Upserting dense vectors is not supported for sparse indexes",
)

_TWO_ITEMS: list[dict[str, Any]] = [{"id": "a"}, {"id": "b"}]


def _rest_error(status: int, message: str) -> ApiError:
    """The exception the REST client raises for a gateway error body."""
    response = httpx.Response(
        status,
        json={"code": 3, "message": message, "details": []},
        request=httpx.Request("POST", "https://idx.svc.pinecone.io/vectors/upsert"),
    )
    with pytest.raises(ApiError) as caught:
        _raise_for_status(response)
    return caught.value


def _grpc_error(message: str) -> ApiError:
    """What the gRPC channel raises for ``INVALID_ARGUMENT`` (see rust/src/transport.rs)."""
    return ApiError(message, status_code=400, code="INVALID_ARGUMENT")


@given(
    actual=st.integers(min_value=1, max_value=4096), max_mb=st.integers(min_value=1, max_value=64)
)
def test_vector_upsert_size_rejection_splits_over_rest_and_grpc(actual: int, max_mb: int) -> None:
    message = _vector_upsert_too_large(actual, max_mb)
    assert _is_payload_too_large(_rest_error(400, message), _TWO_ITEMS)
    assert _is_payload_too_large(_grpc_error(message), _TWO_ITEMS)


@given(
    operation=st.sampled_from(["upsert", "update"]),
    limit_mb=st.integers(min_value=1, max_value=64),
    counts_derived=st.booleans(),
    status=st.sampled_from([400, 413]),
)
def test_documents_size_rejection_splits(
    operation: str, limit_mb: int, counts_derived: bool, status: int
) -> None:
    message = _documents_too_large(operation, limit_mb, counts_derived)
    assert _is_payload_too_large(_rest_error(status, message), _TWO_ITEMS)


@pytest.mark.parametrize("message", _UNRELATED_400S)
def test_unrelated_400s_from_the_same_routes_do_not_split(message: str) -> None:
    assert not _is_payload_too_large(_rest_error(400, message), _TWO_ITEMS)
    assert not _is_payload_too_large(_grpc_error(message), _TWO_ITEMS)


def test_a_single_item_size_rejection_is_final() -> None:
    message = _vector_upsert_too_large(3, 2)
    assert not _is_payload_too_large(_rest_error(400, message), [{"id": "a"}])
    assert not _is_payload_too_large(_rest_error(413, "Payload Too Large"), [{"id": "a"}])
