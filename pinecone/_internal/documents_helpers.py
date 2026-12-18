"""Shared request-building and validation helpers for document operations.

Both the sync :class:`~pinecone.index.Index` and the async twin build their
document request bodies through these helpers, so the two transports emit
byte-identical wire bodies and raise byte-identical validation errors.

Validation and serialization are delegated to the typed request models in
:mod:`pinecone.models.documents.requests`; these helpers adapt their plain
:class:`ValueError` vocabulary into the SDK's :class:`PineconeValueError`
and add the cross-record checks (duplicate ``_id``, per-position error
context) the models cannot see.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import math
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

import msgspec
import msgspec.structs

from pinecone._internal.http_client import _encode_json
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError, ValidationError
from pinecone.models.documents.document import DocumentRecord, UpdateDocumentRecord
from pinecone.models.documents.fusion import RrfFusion
from pinecone.models.documents.requests import (
    DeleteDocumentsRequest,
    FetchDocumentsRequest,
    ListDocumentsRequest,
    SearchDocumentsRequest,
    UpdateDocumentsRequest,
    _NotAnIntegerError,
)
from pinecone.models.documents.score_by import DocumentScoringMethod
from pinecone.utils.filter_builder import Condition

_MAX_DOCUMENTS_PER_REQUEST = 1000

_PASSTHROUGH_TYPES = (
    decimal.Decimal,
    datetime.datetime,
    datetime.date,
    datetime.time,
    datetime.timedelta,
    uuid.UUID,
    bytes,
    bytearray,
    memoryview,
)

_UPDATE_VALUE_FIELDS = ("documents", "set_fields")
_SCALAR_TYPES = frozenset({str, int, float, bool, type(None)})

_EXACT_FLOAT_INT_LIMIT = 2**53
_PRECISION_WALK_MAX_DEPTH = 256


def _imprecise_integer_paths(value: Any, path: str) -> list[str]:
    """Return the paths in *value* that hold an integer a 64-bit float cannot represent.

    Pinecone stores every number as a 64-bit float, which holds integers exactly
    only up to 2**53 in magnitude. A list whose ``min`` and ``max`` both fall
    within that bound is skipped in C, so dense vectors cost almost nothing.
    """
    found: list[str] = []
    stack: list[tuple[Any, str, int]] = [(value, path, 0)]
    while stack:
        item, where, depth = stack.pop()
        if isinstance(item, int):
            if not isinstance(item, bool) and abs(item) > _EXACT_FLOAT_INT_LIMIT:
                found.append(where)
        elif depth >= _PRECISION_WALK_MAX_DEPTH:
            continue
        elif isinstance(item, dict):
            stack.extend(
                (child, f"{where}.{key}", depth + 1) for key, child in reversed(item.items())
            )
        elif isinstance(item, (list, tuple)) and item:
            try:
                if max(item) <= _EXACT_FLOAT_INT_LIMIT and min(item) >= -_EXACT_FLOAT_INT_LIMIT:
                    continue
            except TypeError:
                pass
            stack.extend(
                (item[index], f"{where}[{index}]", depth + 1)
                for index in reversed(range(len(item)))
            )
    return found


def _warn_on_imprecise_integers(value: Any, path: str) -> None:
    """Warn, without rejecting, when *value* holds an integer above 2**53 in magnitude.

    The request is still sent: the server accepts such a value and stores it
    rounded, so a caller that tolerates the rounding keeps working. The
    ``stacklevel`` assumes the call chain keyword-only wrapper -> public method ->
    body builder -> here; the tests pin the warning to the caller's line.
    """
    paths = _imprecise_integer_paths(value, path)
    if not paths:
        return
    others = len(paths) - 1
    more = f" (as do {others} other values in this request)" if others > 1 else ""
    if others == 1:
        more = " (as does 1 other value in this request)"
    warnings.warn(
        f"{paths[0]} holds an integer larger than 2**53 in magnitude{more}. Pinecone "
        "stores document numbers as 64-bit floats, so it is stored and returned rounded, "
        "and a filter on it may also match documents whose values round to the same "
        "float. To keep it exact, store it as a string.",
        UserWarning,
        stacklevel=5,
    )


def _to_wire_fields(item: dict[str, Any]) -> dict[str, Any]:
    """Return *item* with every SDK struct value (e.g. ``SparseValues``) as a plain dict.

    A struct holding a value ``msgspec.to_builtins`` refuses is copied with
    that value left in place, so the request encoder reports its path.
    """
    return {key: _struct_to_builtins(value) for key, value in item.items()}


def _struct_to_builtins(value: Any) -> Any:
    if not isinstance(value, msgspec.Struct):
        return value
    try:
        return msgspec.to_builtins(value, builtin_types=_PASSTHROUGH_TYPES)
    except (TypeError, RecursionError):
        return _structs_as_dicts(value)


def _to_builtins(
    request: msgspec.Struct, enc_hook: Callable[[Any], Any] | None = None
) -> dict[str, Any]:
    """Return *request* as a plain dict, leaving caller values for the JSON encoder.

    ``msgspec.to_builtins`` would turn a ``Decimal`` or ``bytes`` into a string,
    so a number would be stored, or filtered on, as text. Passing those types
    through untouched lets the request encoder handle them exactly as it does
    on ``upsert``: refuse ``Decimal`` and ``bytes`` with the field's path, and
    encode ``datetime``/``date``/``time``/``UUID`` the same way.

    ``to_builtins`` also turns a ``set`` into a list whatever ``builtin_types``
    says, so a set in an update's ``documents`` or ``set_fields`` is refused here
    first, as the encoder refuses it on ``upsert``. A set in a ``filter`` is sent
    as a list. ``enc_hook`` turns any other caller value into builtins.
    """
    for name in _UPDATE_VALUE_FIELDS:
        if name in request.__struct_fields__:
            _refuse_sets(getattr(request, name), name)
    try:
        body: dict[str, Any] = msgspec.to_builtins(
            request, builtin_types=_PASSTHROUGH_TYPES, enc_hook=enc_hook
        )
    except (TypeError, RecursionError) as exc:
        raise _unencodable_request_error(request, exc) from exc
    return body


def _unencodable_request_error(
    request: msgspec.Struct, exc: Exception
) -> PineconeTypeError | PineconeValueError:
    """Return the error ``upsert`` raises for the value ``msgspec.to_builtins`` refused.

    ``msgspec`` names neither the field nor the value, and raises
    ``RecursionError`` for a dict that contains itself. The request is handed,
    as the caller wrote it but with its SDK structs as dicts, to the request
    encoder, which reports the offending path.
    """
    try:
        _encode_json(_structs_as_dicts(request))
    except (PineconeTypeError, PineconeValueError) as error:
        return error
    return PineconeTypeError(f"Request body cannot be JSON-encoded: {exc}")


def _structs_as_dicts(value: Any) -> Any:
    """Copy *value* with every SDK struct as a dict of its wire fields and every set as a list.

    These are the conversions ``msgspec.to_builtins`` makes, so the encoder's
    walk passes over a valid ``score_by`` clause or nested ``SparseValues``
    to the value it cannot write. Every other value is kept as is. A
    container that holds itself stays a cycle in the copy, so the encoder
    reports it as it does on ``upsert``.
    """
    copies: dict[int, Any] = {}
    pending: list[tuple[Any, Any]] = []

    def copy_of(item: Any) -> Any:
        if isinstance(item, (msgspec.Struct, dict)):
            empty: Any = {}
        elif isinstance(item, (list, tuple, set, frozenset)):
            empty = []
        else:
            return item
        key = id(item)
        if key not in copies:
            copies[key] = empty
            pending.append((item, empty))
        return copies[key]

    root = copy_of(value)
    while pending:
        source, target = pending.pop()
        if isinstance(source, msgspec.Struct):
            for field in msgspec.structs.fields(source):
                target[field.encode_name] = copy_of(getattr(source, field.name))
        elif isinstance(source, dict):
            for key, item in source.items():
                target[key] = copy_of(item)
        else:
            target.extend(copy_of(item) for item in source)
    return root


def _refuse_sets(value: Any, path: str) -> None:
    """Walk what ``to_builtins`` walks: dicts, lists, tuples, structs, dataclasses, attrs.

    A list holding only scalars, such as a dense vector, is skipped in C.
    """
    stack: list[tuple[Any, str, int]] = [(value, path, 0)]
    while stack:
        item, where, depth = stack.pop()
        if isinstance(item, (set, frozenset)):
            raise PineconeTypeError(
                f"Request body cannot be JSON-encoded: value of type {type(item).__name__} "
                "is not JSON-serializable. Convert it to a str, int, float, bool, list, "
                "dict, or None first",
                where,
            )
        if depth >= _PRECISION_WALK_MAX_DEPTH:
            continue
        if isinstance(item, dict):
            stack.extend(
                (child, f"{where}.{key}", depth + 1) for key, child in reversed(item.items())
            )
        elif isinstance(item, (list, tuple)) and not set(map(type, item)) <= _SCALAR_TYPES:
            stack.extend(
                (item[index], f"{where}[{index}]", depth + 1)
                for index in reversed(range(len(item)))
            )
        elif isinstance(item, msgspec.Struct):
            stack.extend(
                (getattr(item, name), f"{where}.{name}", depth + 1)
                for name in reversed(item.__struct_fields__)
            )
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            stack.extend(
                (getattr(item, field.name), f"{where}.{field.name}", depth + 1)
                for field in reversed(dataclasses.fields(item))
            )
        elif hasattr(type(item), "__attrs_attrs__"):
            stack.extend(
                (getattr(item, attribute.name), f"{where}.{attribute.name}", depth + 1)
                for attribute in reversed(type(item).__attrs_attrs__)
            )


def _check_documents(documents: object) -> None:
    """Reject a ``documents`` that is a lone document, a mapping, a string, or not iterable."""
    if isinstance(documents, (str, bytes, Mapping)) or not isinstance(documents, Iterable):
        raise PineconeTypeError(
            f"documents must be a list of documents, got {type(documents).__name__}; "
            "wrap a single document in a list, as in documents=[document]"
        )


def _encode_document_namespace(namespace: str) -> str:
    """Validate a documents-operation namespace and URL-encode it as a path segment.

    Document operations address the namespace in the URL path, so unlike the
    vector operations there is no empty-string default — the namespace must be
    a non-empty string, and characters that are not path-safe (``/``, spaces,
    ``%``, non-ASCII) are percent-encoded so they cannot change the route.

    Raises:
        :exc:`PineconeValueError`: If *namespace* is not a non-empty string.
    """
    if not isinstance(namespace, str):
        raise ValidationError("namespace must be a string")
    if not namespace or not namespace.strip():
        raise ValidationError("namespace must be a non-empty string")
    return quote(namespace, safe="")


def _validate_documents(
    documents: Sequence[Mapping[str, Any] | DocumentRecord],
    *,
    max_documents: int | None = _MAX_DOCUMENTS_PER_REQUEST,
) -> list[dict[str, Any]]:
    """Validate documents for upsert and normalize them to wire-shape dicts.

    A document list is accepted if and only if every element is a dict or
    :class:`DocumentRecord` whose ``_id`` is a non-empty ASCII string of at
    most 512 characters (``^[\\x01-\\x7F]+$``), unique within the list.

    Args:
        documents: The documents to validate.
        max_documents: Per-request cap (1000 for a single upsert request).
            ``None`` disables the cap for callers that split into batches.

    Returns:
        The documents as plain dicts, in input order.

    Raises:
        :exc:`PineconeValueError`: If the list is empty or over *max_documents*,
            or any document violates the ``_id`` contract — the message names
            the position of the offending document.
        :exc:`PineconeTypeError`: If *documents* is a lone document, a
            mapping, a string, or not iterable.
    """
    _check_documents(documents)
    docs = list(documents)
    if not docs:
        raise ValidationError("documents must be a non-empty list")
    if max_documents is not None and len(docs) > max_documents:
        raise ValidationError(
            f"Number of documents ({len(docs)}) exceeds the maximum limit of "
            f"{max_documents} documents per request. Use index.documents.batch_upsert "
            "to split a larger list into multiple requests."
        )
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, doc in enumerate(docs):
        if isinstance(doc, DocumentRecord):
            item = doc.to_dict()
        elif isinstance(doc, Mapping):
            try:
                item = DocumentRecord(dict(doc)).to_dict()
            except ValueError as exc:
                raise ValidationError(f"Document at position {position}: {exc}") from exc
        else:
            raise ValidationError(
                f"Document at position {position} must be a dict or DocumentRecord, "
                f"got {type(doc).__name__}"
            )
        doc_id: str = item["_id"]
        if doc_id in seen:
            raise ValidationError(
                f"Document at position {position} has duplicate '_id' {doc_id!r}; "
                "document IDs must be unique within a request."
            )
        seen.add(doc_id)
        normalized.append(_to_wire_fields(item))
    _warn_on_imprecise_integers(normalized, "documents")
    return normalized


def _validate_update_documents(
    documents: Sequence[Mapping[str, Any] | UpdateDocumentRecord],
) -> list[dict[str, Any]]:
    """Validate per-ID document patches and normalize them to wire-shape dicts.

    A patch list is accepted if and only if every element is a dict or
    :class:`UpdateDocumentRecord` whose ``_id`` satisfies the same contract
    :func:`_validate_documents` enforces, whose ``_remove_fields`` (when
    present) is a list of strings naming no field the same patch also sets,
    and whose ``_id`` is unique within the list.

    Duplicate ``_id`` values are rejected rather than sent: the server
    applies the patches in a request independently, so two patches to one
    document would resolve in an unspecified order. This mirrors the
    duplicate rule ``upsert_documents`` already applies.

    Returns:
        The patches as plain dicts, in input order.

    Raises:
        :exc:`PineconeValueError`: If the list is empty or over 1000 entries,
            or any patch is malformed — the message names the position of the
            offending patch.
        :exc:`PineconeTypeError`: If *documents* is a lone patch, a mapping,
            a string, or not iterable.
    """
    _check_documents(documents)
    docs = list(documents)
    if not docs:
        raise ValidationError("documents must be a non-empty list")
    if len(docs) > _MAX_DOCUMENTS_PER_REQUEST:
        raise ValidationError(
            f"Number of documents ({len(docs)}) exceeds the maximum limit of "
            f"{_MAX_DOCUMENTS_PER_REQUEST} documents per request."
        )
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, doc in enumerate(docs):
        if isinstance(doc, UpdateDocumentRecord):
            item = doc.to_dict()
        elif isinstance(doc, Mapping):
            try:
                item = UpdateDocumentRecord(dict(doc)).to_dict()
            except ValueError as exc:
                raise ValidationError(f"Document at position {position}: {exc}") from exc
        else:
            raise ValidationError(
                f"Document at position {position} must be a dict or UpdateDocumentRecord, "
                f"got {type(doc).__name__}"
            )
        doc_id: str = item["_id"]
        if doc_id in seen:
            raise ValidationError(
                f"Document at position {position} has duplicate '_id' {doc_id!r}; "
                "document IDs must be unique within a request."
            )
        seen.add(doc_id)
        normalized.append(_to_wire_fields(item))
    return normalized


def _check_filter(filter: object) -> None:
    """Reject a ``filter`` that is not a mapping, naming ``.to_dict()`` for a ``Condition``."""
    if filter is None or isinstance(filter, Mapping):
        return
    hint = (
        "call .to_dict() on a filter-builder Condition to get one"
        if isinstance(filter, Condition)
        else "pass a dict such as {'field': {'$eq': 'value'}}"
    )
    raise PineconeTypeError(f"filter must be a dict, got {type(filter).__name__}; {hint}")


def _check_score_by(score_by: object) -> None:
    """Reject a ``score_by`` that is a lone clause, a mapping, or a string."""
    if isinstance(score_by, (str, bytes, Mapping)) or not isinstance(score_by, Iterable):
        raise PineconeTypeError(
            f"score_by must be a list of scoring clauses, got {type(score_by).__name__}; "
            "wrap a single clause in a list, as in score_by=[clause]"
        )


def _names(name: str, value: Sequence[str] | None) -> list[str] | None:
    """Return ``value`` as a list, rejecting a bare ``str`` that would split into characters."""
    if value is None:
        return None
    if isinstance(value, str):
        raise PineconeTypeError(
            f"{name} must be a sequence of strings, not a single str; "
            f"pass [{value!r}] to name one entry."
        )
    return list(value)


def _encode_array_like(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    raise PineconeTypeError(f"a value of type {type(value).__name__} is not JSON-serializable")


def _decimal_as_number(value: decimal.Decimal) -> int | float:
    if value.is_nan():
        return math.nan
    if value.is_finite() and value == value.to_integral_value() and abs(value) < 2**63:
        return int(value)
    return float(value)


def _decimals_as_numbers(value: Any) -> None:
    """Replace, in place, every ``Decimal`` in the builtins *value* with a number.

    A whole number that fits in a signed 64-bit integer becomes an int, and any
    other Decimal a float. A Decimal NaN or infinity, or one too large for a float,
    becomes the float NaN or infinity, which the request encoder then refuses as it
    refuses a float one. A list holding only scalars, such as a dense vector, is
    skipped in C.
    """
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            entries: Iterable[tuple[Any, Any]] = item.items()
        elif isinstance(item, list) and not set(map(type, item)) <= _SCALAR_TYPES:
            entries = enumerate(item)
        else:
            continue
        for key, child in list(entries):
            if isinstance(child, decimal.Decimal):
                item[key] = _decimal_as_number(child)
            else:
                stack.append(child)


def _array_likes_as_lists(request: SearchDocumentsRequest) -> SearchDocumentsRequest:
    """Return *request* with array-likes and Decimals in ``score_by`` and ``fusion`` as builtins.

    Only there does search take a value with a ``tolist()`` method, such as a numpy
    array or scalar, or a ``Decimal``, which is sent as an int when it is a whole
    number and as a float otherwise. The request is
    validated already, so the converted values are assigned in place. Such a value
    anywhere else, such as in ``filter``, is left for the request encoder to refuse,
    as ``fetch``, ``delete`` and ``update`` do.
    """
    try:
        score_by, fusion = msgspec.to_builtins(
            (request.score_by, request.fusion),
            builtin_types=_PASSTHROUGH_TYPES,
            enc_hook=_encode_array_like,
        )
    except (TypeError, RecursionError) as exc:
        raise _unencodable_request_error(request, exc) from exc
    _decimals_as_numbers(score_by)
    _decimals_as_numbers(fusion)
    request.score_by = score_by
    request.fusion = fusion
    return request


def _build_search_documents_body(
    *,
    score_by: Sequence[DocumentScoringMethod | Mapping[str, Any]],
    top_k: int,
    include_fields: Sequence[str] | None,
    filter: Mapping[str, Any] | None,
    fusion: RrfFusion | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and validate a ``search_documents`` request body.

    Dict clauses and a dict ``fusion`` are sent as given, in the caller's key order,
    even where the request holds one as its clause class. An array with a ``tolist()``
    method inside one, such as a numpy array, is encoded as a list, and a ``Decimal``
    as an int when it is a whole number and as a float otherwise. A numpy value or
    ``Decimal`` in ``filter`` is refused, as on ``fetch``, ``delete`` and ``update``.

    Raises:
        :exc:`PineconeTypeError`: If ``top_k`` is not an integer (a bool is not
            accepted).
        :exc:`PineconeValueError`: If ``score_by`` is empty or over 100 clauses, or
            if ``top_k`` is outside [1, 10000].
        :exc:`PineconeTypeError`: If ``score_by`` is a single clause, mapping, or string
            rather than a list, holds an item that is neither a dict nor one of the
            six clause types, ``filter`` is not a dict, ``fusion`` is neither a dict
            nor an ``RrfFusion``, or a dict holds a value that cannot be encoded as
            JSON.
    """
    _check_score_by(score_by)
    _check_filter(filter)
    clauses = [dict(item) if isinstance(item, Mapping) else item for item in score_by]
    fused = dict(fusion) if isinstance(fusion, Mapping) else fusion
    try:
        request = SearchDocumentsRequest(
            score_by=clauses,
            top_k=top_k,
            include_fields=_names("include_fields", include_fields),
            filter=dict(filter) if filter is not None else None,
            fusion=fused,
        )
    except _NotAnIntegerError as exc:
        raise PineconeTypeError(str(exc)) from exc
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    request.score_by = clauses
    request.fusion = fused
    return _to_builtins(_array_likes_as_lists(request))


def _build_fetch_documents_body(
    *,
    ids: Sequence[str] | None,
    filter: Mapping[str, Any] | None,
    include_fields: Sequence[str] | None,
    pagination_token: str | None,
    limit: int | None,
) -> dict[str, Any]:
    """Build and validate a ``fetch_documents`` request body.

    Raises:
        :exc:`PineconeTypeError`: If ``limit`` is not an integer (a bool is not
            accepted).
        :exc:`PineconeValueError`: If both or neither of ``ids`` and ``filter``
            are provided, ``filter`` is empty, ``ids`` exceeds 1000 entries,
            ``pagination_token`` is passed without ``filter``, or ``limit``
            falls outside 1-10000.
    """
    _check_filter(filter)
    try:
        request = FetchDocumentsRequest(
            ids=_names("ids", ids),
            filter=dict(filter) if filter is not None else None,
            include_fields=_names("include_fields", include_fields),
            pagination_token=pagination_token,
            limit=limit,
        )
    except _NotAnIntegerError as exc:
        raise PineconeTypeError(str(exc)) from exc
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    return _to_builtins(request)


def _build_delete_documents_body(
    *,
    ids: Sequence[str] | None,
    filter: Mapping[str, Any] | None,
    delete_all: bool,
) -> dict[str, Any]:
    """Build and validate a ``delete_documents`` request body.

    Raises:
        :exc:`PineconeValueError`: If zero or more than one of ``ids``,
            ``filter``, and ``delete_all`` are provided, ``filter`` is empty,
            or ``ids`` exceeds 1000 entries.
        :exc:`PineconeTypeError`: If ``ids`` is a bare ``str``.
    """
    _check_filter(filter)
    try:
        request = DeleteDocumentsRequest(
            ids=_names("ids", ids),
            filter=dict(filter) if filter is not None else None,
            delete_all=True if delete_all else None,
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    return _to_builtins(request)


def _build_update_documents_body(
    *,
    documents: Sequence[Mapping[str, Any] | UpdateDocumentRecord] | None,
    filter: Mapping[str, Any] | None,
    set_fields: Mapping[str, Any] | None,
    remove_fields: Sequence[str] | None,
) -> dict[str, Any]:
    """Build and validate an ``update_documents`` request body.

    Per-ID patches go through :func:`_validate_update_documents` first, so a
    malformed patch is reported with its position before the envelope's
    selector rules are applied.

    Raises:
        :exc:`PineconeValueError`: If ``documents`` is combined with any of
            the by-filter fields, neither ``documents`` nor ``filter`` is
            provided, ``set_fields``/``remove_fields`` are passed without
            ``filter``, ``filter`` is empty or carries no patch, or any
            per-ID patch is malformed.
    """
    _check_filter(filter)
    normalized = _validate_update_documents(documents) if documents is not None else None
    try:
        request = UpdateDocumentsRequest(
            documents=list(normalized) if normalized is not None else None,
            filter=dict(filter) if filter is not None else None,
            set_fields=_to_wire_fields(dict(set_fields)) if set_fields is not None else None,
            remove_fields=_names("remove_fields", remove_fields),
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    body = _to_builtins(request)
    if normalized is not None:
        _warn_on_imprecise_integers(normalized, "documents")
    if set_fields is not None:
        _warn_on_imprecise_integers(body.get("set_fields"), "set_fields")
    return body


def _build_list_documents_body(
    *,
    prefix: str | None,
    limit: int | None,
    pagination_token: str | None,
) -> dict[str, Any]:
    """Build and validate a ``list_documents`` request body.

    Raises:
        :exc:`PineconeTypeError`: If ``limit`` is not an integer (a bool is not
            accepted).
        :exc:`PineconeValueError`: If ``prefix`` is over 512 characters or
            contains a character outside ``\\x01``-``\\x7F``, or ``limit``
            falls outside 1-100.
    """
    try:
        request = ListDocumentsRequest(
            prefix=prefix,
            limit=limit,
            pagination_token=pagination_token,
        )
    except _NotAnIntegerError as exc:
        raise PineconeTypeError(str(exc)) from exc
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    return _to_builtins(request)
