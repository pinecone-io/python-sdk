"""Request building shared by the sync and async bulk import resources."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from pinecone._internal.validation import require_non_empty
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError


def import_path(id: str | int) -> str:
    """Return the request path of one import, after checking its ID.

    Raises:
        :exc:`PineconeTypeError`: If *id* is neither a ``str`` nor an ``int``.
        :exc:`PineconeValueError`: If *id* is empty or exceeds 1000 characters.
    """
    if not isinstance(id, (str, int)):
        raise PineconeTypeError(f"id must be a string or an integer, got {type(id).__name__}")
    str_id = str(id)
    if not 1 <= len(str_id) <= 1000:
        raise PineconeValueError(
            f"import id must be between 1 and 1000 characters, got {len(str_id)}"
        )
    return f"/bulk/imports/{quote(str_id, safe='')}"


def start_import_body(
    uri: str, error_mode: str | None, integration_id: str | None
) -> dict[str, Any]:
    """Build the start-import request body, with *error_mode* lowercased."""
    body: dict[str, Any] = {"uri": uri}
    if error_mode is not None:
        require_non_empty("error_mode", error_mode)
        body["errorMode"] = {"onError": error_mode.lower()}
    if integration_id is not None:
        body["integrationId"] = integration_id
    return body


def list_imports_params(limit: int | None, pagination_token: str | None) -> dict[str, Any]:
    """Build the query parameters for one page of imports."""
    params: dict[str, Any] = {}
    if limit is not None:
        params["limit"] = limit
    if pagination_token is not None:
        params["paginationToken"] = pagination_token
    return params
