"""Every exception the Pinecone SDK raises.

Two families live here:

- :class:`ApiError` and its subclasses mean the server answered with an HTTP
  error status.
- The rest are raised by the client with no round trip: argument validation,
  transport failures, and responses the SDK could not decode.

All of them derive from :class:`PineconeError`.
"""

from __future__ import annotations

from enum import Enum

TYPE_CHECKING = False

if TYPE_CHECKING:
    from typing import Any


class PineconeError(Exception):
    """Base class for every exception the SDK raises.

    Catch this when one handler should cover any SDK failure; catch a subclass
    when a particular failure needs its own recovery. ``message`` holds the
    text the SDK or the server produced.

    Four subclasses also derive from a builtin — :class:`PineconeValueError`
    from :class:`ValueError`, :class:`PineconeTypeError` from
    :class:`TypeError`, :class:`PineconeRuntimeError` from
    :class:`RuntimeError`, :class:`PineconeTimeoutError` from
    :class:`TimeoutError` — so an ``except ValueError`` already in your code
    catches those without importing anything from Pinecone.

    Examples:
        >>> from pinecone import NotFoundError, PineconeError
        >>> try:
        ...     raise NotFoundError(message="No index named 'movie-recommendations'")
        ... except PineconeError as exc:
        ...     print(type(exc).__name__, exc.message)
        NotFoundError No index named 'movie-recommendations'

    .. seealso::
       `Error handling <https://sdk.pinecone.io/python/guides/error-handling.html>`__
       — which errors a given call produces, what
       the SDK retries before raising, and how to order handlers.
    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        # The default rebuilds by calling cls(*self.args), which fails for a subclass
        # whose __init__ takes arguments other than the message, so an error raised in
        # a ProcessPoolExecutor worker could not be sent back to the parent.
        return (_restore_error, (type(self), self.args), self.__dict__)


def _restore_error(cls: type[PineconeError], args: tuple[Any, ...]) -> PineconeError:
    error = cls.__new__(cls)
    error.args = args
    return error


class ErrorReason(str, Enum):
    """Reasons the API documents for :attr:`ApiError.reason`.

    Each member is a ``str``, so ``exc.reason == ErrorReason.TOO_MANY_DOCUMENTS``
    compares the plain string the server sent. ``reason`` itself stays a
    ``str``, and this enum doesn't name every reason: the namespace-alias
    endpoints document more, and new reasons may be added. Compare ``reason``
    to a plain string for any reason not listed here, and treat one you don't
    recognize as if ``reason`` were ``None`` and act on ``code``.

    Attributes:
        RESOURCE_INCOMPATIBLE_WITH_API_VERSION: With error code
            ``FAILED_PRECONDITION`` (:class:`FailedPreconditionError`), when a call names an
            index, collection, backup, or restore job that uses features the
            SDK's API version can't represent. Retrying with the same API
            version fails. :attr:`ApiError.typed_details` carries
            ``api_version``, ``minimum_api_version``, and
            ``preview_api_version``; when both version keys are absent, no
            public API version can act on the resource yet.
        TOO_MANY_DOCUMENTS: With error code ``INVALID_ARGUMENT``, when a
            documents request sends more documents than the operation takes.
            ``limit_documents`` and ``actual_documents`` give the limit and the
            count sent.
        RATE_LIMIT_EXCEEDED: With error code ``RESOURCE_EXHAUSTED``, when a
            per-second or per-minute limit was hit; the same request can
            succeed after backing off. When an embedding limit sets it, ``field``
            and ``model`` are present.
        MONTHLY_LIMIT_EXCEEDED: With error code ``RESOURCE_EXHAUSTED``, when a
            limit for the current month was hit; retrying fails until the limit
            resets or the plan changes. When an embedding limit sets it, ``field``
            and ``model`` are present.
        NAME_IN_USE_BY_ALIAS: With error code ``ALREADY_EXISTS``
            (:class:`ConflictError`), when creating a namespace, or a vector
            upsert that would create one, uses a name a namespace alias already
            holds. Write to the alias's target namespace instead.
        NAMESPACE_TARGETED_BY_ALIAS: With error code ``FAILED_PRECONDITION``
            (:class:`FailedPreconditionError`), when deleting a namespace that
            one or more aliases point at. Repoint or delete those aliases first.
        NAMESPACE_OPERATION_ON_ALIAS: With error code ``FAILED_PRECONDITION``
            (:class:`FailedPreconditionError`), when describing or
            deleting a namespace by a name that belongs to an alias. Use the
            namespace-alias operations for aliases.
        WRITE_TO_ALIAS: With error code ``FAILED_PRECONDITION``
            (:class:`FailedPreconditionError`), when a vector delete or update
            addresses a namespace alias. Writes must address a namespace
            directly.

    The alias reasons are set by the vector and namespace operations. The same
    conditions on :attr:`~pinecone.index.Index.documents` raise the same classes
    with ``reason`` ``None``.
    """

    RESOURCE_INCOMPATIBLE_WITH_API_VERSION = "RESOURCE_INCOMPATIBLE_WITH_API_VERSION"
    TOO_MANY_DOCUMENTS = "TOO_MANY_DOCUMENTS"
    RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"
    MONTHLY_LIMIT_EXCEEDED = "MONTHLY_LIMIT_EXCEEDED"
    NAME_IN_USE_BY_ALIAS = "NAME_IN_USE_BY_ALIAS"
    NAMESPACE_TARGETED_BY_ALIAS = "NAMESPACE_TARGETED_BY_ALIAS"
    NAMESPACE_OPERATION_ON_ALIAS = "NAMESPACE_OPERATION_ON_ALIAS"
    WRITE_TO_ALIAS = "WRITE_TO_ALIAS"


class ErrorDetails:
    """A typed view of the keys the API documents for :attr:`ApiError.details`.

    Get one from :attr:`ApiError.typed_details`. Each attribute is ``None``
    when its key is absent or its value is not of the documented type, and
    which keys are set depends on the :attr:`ApiError.reason`. A
    ``google.rpc.ErrorInfo`` carries every value as a string, so an integer
    attribute also reads a string of decimal digits.

    Attributes:
        api_version: ``api_version``, the API version of the request. Set with
            :attr:`ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION`.
        minimum_api_version: ``minimum_api_version``, the earliest generally
            available API version that can act on the resource; every later
            one can too.
        preview_api_version: ``preview_api_version``, the earliest early-access
            API version that can act on the resource.
        limit_documents: ``limit_documents``, the most documents one request
            takes. Set with :attr:`ErrorReason.TOO_MANY_DOCUMENTS`.
        actual_documents: ``actual_documents``, how many documents the request
            sent. Set with :attr:`ErrorReason.TOO_MANY_DOCUMENTS`.
        field: ``field``, the name of the field being embedded. Set with
            :attr:`ErrorReason.RATE_LIMIT_EXCEEDED` and
            :attr:`ErrorReason.MONTHLY_LIMIT_EXCEEDED` for embedding limits.
        model: ``model``, the name of the embedding model, set alongside
            ``field``.
    """

    __slots__ = (
        "actual_documents",
        "api_version",
        "field",
        "limit_documents",
        "minimum_api_version",
        "model",
        "preview_api_version",
    )

    def __init__(
        self,
        *,
        api_version: str | None = None,
        minimum_api_version: str | None = None,
        preview_api_version: str | None = None,
        limit_documents: int | None = None,
        actual_documents: int | None = None,
        field: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_version = api_version
        self.minimum_api_version = minimum_api_version
        self.preview_api_version = preview_api_version
        self.limit_documents = limit_documents
        self.actual_documents = actual_documents
        self.field = field
        self.model = model

    @classmethod
    def _from_mapping(cls, details: dict[str, Any]) -> ErrorDetails:
        return cls(
            api_version=_detail_str(details, "api_version"),
            minimum_api_version=_detail_str(details, "minimum_api_version"),
            preview_api_version=_detail_str(details, "preview_api_version"),
            limit_documents=_detail_int(details, "limit_documents"),
            actual_documents=_detail_int(details, "actual_documents"),
            field=_detail_str(details, "field"),
            model=_detail_str(details, "model"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ErrorDetails):
            return NotImplemented
        return all(getattr(self, n) == getattr(other, n) for n in self.__slots__)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        parts = [
            f"{n}={getattr(self, n)!r}" for n in self.__slots__ if getattr(self, n) is not None
        ]
        return f"ErrorDetails({', '.join(parts)})"


def _detail_str(details: dict[str, Any], key: str) -> str | None:
    value = details.get(key)
    return value if isinstance(value, str) else None


def _detail_int(details: dict[str, Any], key: str) -> int | None:
    value = details.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer() and abs(value) <= 2**53:
        return int(value)
    if isinstance(value, str):
        digits = value.removeprefix("-")
        if digits.isascii() and digits.isdigit() and len(digits) <= 16:
            number = int(value)
            if abs(number) <= 2**53:
                return number
    return None


class ApiError(PineconeError):
    """The server answered with an HTTP error status.

    Every status-specific class below derives from this one, so
    ``except ApiError`` catches all of them. A status with no dedicated
    subclass reaches the caller as a bare ``ApiError`` — ``400`` and ``422``,
    which are what a request the server considers malformed produces.

    The attributes mirror the API's error object:

    - ``status_code`` says which class of failure it was.
    - ``code`` is the server's error code, such as ``"INVALID_ARGUMENT"``.
    - ``reason`` names the exact cause, such as ``"TOO_MANY_DOCUMENTS"``,
      when the server names one. Only some errors set it, so it is often
      ``None``. New reasons may be added; treat one you don't recognize as if
      it were ``None`` and act on ``code``.
    - ``details`` is the dict of machine-readable facts that goes with the
      reason, or ``None``. :attr:`typed_details` reads its documented keys as
      typed attributes.

    ``details`` holds only a JSON object. When the server sends another shape,
    such as a list or a string, ``details`` is ``None`` and the value stays in
    ``body["error"]["details"]``.

    Branch on ``code`` and ``reason``, never on the message text.

    ``body`` is the parsed JSON response, or ``None`` when the response is
    not JSON. ``str(exc)`` renders the status, the error code, the reason and
    details when set, and the request id; quote ``request_id`` when you open
    a support ticket.

    Over gRPC, ``code`` is the gRPC status name, and ``reason`` and
    ``details`` come from a ``google.rpc.ErrorInfo`` attached to the status,
    when there is one; its metadata values are strings.

    ``code`` is an open set: new values may appear in later releases. Treat
    a value you don't recognize like ``"UNKNOWN"`` rather than matching
    exhaustively.

    The constructor takes ``code=``, or ``error_code=``, its older name. Pass
    one of them: when both are given and differ, it raises
    :exc:`PineconeValueError`.

    Examples:
        >>> from pinecone import ApiError
        >>> exc = ApiError(
        ...     "No index named 'movie-recommendations'",
        ...     404,
        ...     body={"error": {"code": "NOT_FOUND"}},
        ...     request_id="req-9f2c",
        ... )
        >>> print(exc)
        [404] No index named 'movie-recommendations' (request_id: req-9f2c)
        >>> exc.status_code, exc.body["error"]["code"]
        (404, 'NOT_FOUND')

    .. seealso::
       `Error handling <https://sdk.pinecone.io/python/guides/error-handling.html>`__
       — the full attribute table, and the
       handler shape for each status.
    """

    def __init__(
        self,
        message: str,
        status_code: int,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if code is not None and error_code is not None and code != error_code:
            raise PineconeValueError(
                f"code={code!r} and error_code={error_code!r} disagree; "
                f"error_code is the older name for code, so pass only code={code!r}"
            )
        self.status_code = status_code
        self.body = body
        self.reason = reason
        self.headers = headers
        self.code = code if code is not None else error_code
        self.request_id = request_id
        self.details = details
        super().__init__(message)

    @property
    def error_code(self) -> str | None:
        """A backwards-compatibility shim for :attr:`code`, the older name.

        Reading it returns :attr:`code` and assigning to it sets :attr:`code`,
        so code that reads or sets ``error_code`` keeps working; new code uses
        :attr:`code`.

        .. deprecated:: 11.0
           Use :attr:`code`. ``error_code`` keeps working and emits no warning.
        """
        return getattr(self, "code", None)

    @error_code.setter
    def error_code(self, value: str | None) -> None:
        self.code = value

    @property
    def typed_details(self) -> ErrorDetails | None:
        """The documented keys of :attr:`details` as typed attributes.

        ``None`` when the response carried no details. Read :attr:`details`
        for keys :class:`ErrorDetails` does not name.

        Examples:
            >>> from pinecone import ApiError, ErrorReason
            >>> exc = ApiError(
            ...     "Index 'movie-recommendations' needs a newer API version",
            ...     412,
            ...     reason="RESOURCE_INCOMPATIBLE_WITH_API_VERSION",
            ...     details={"api_version": "2026-10", "minimum_api_version": "2027-04"},
            ... )
            >>> if exc.reason == ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION:
            ...     print(exc.typed_details.minimum_api_version)
            2027-04
        """
        details = getattr(self, "details", None)
        if not isinstance(details, dict):
            return None
        return ErrorDetails._from_mapping(details)

    def __str__(self) -> str:
        try:
            prefix = f"{self.status_code}"
            if self.code:
                prefix = f"{prefix} {self.code}"
            base = f"[{prefix}] {self.message}"
            extra = []
            if self.reason:
                extra.append(f"reason: {self.reason}")
            if self.details:
                extra.append(f"details: {self.details!r}")
            if extra:
                base = f"{base} ({', '.join(extra)})"
            if self.request_id:
                base = f"{base} (request_id: {self.request_id})"
            return base
        except Exception:
            # Never let __str__ raise — that would mask the original error.
            try:
                return f"[{self.status_code}] {self.message}"
            except Exception:
                return "<ApiError: unrenderable>"

    def __repr__(self) -> str:
        try:
            msg = self.message
            if len(msg) > 100:
                msg = msg[:97] + "..."
        except Exception:
            msg = "<unrenderable>"
        parts = [
            f"status_code={self.status_code}",
            f"message={msg!r}",
        ]
        if self.code is not None:
            parts.append(f"code={self.code!r}")
        if self.reason is not None:
            parts.append(f"reason={self.reason!r}")
        if self.details is not None:
            parts.append(f"details={self.details!r}")
        if self.request_id is not None:
            parts.append(f"request_id={self.request_id!r}")
        if self.body is not None:
            try:
                parts.append(f"body={self.body!r}")
            except Exception:
                parts.append("body=<unrenderable>")
        return f"{type(self).__name__}({', '.join(parts)})"


class NotFoundError(ApiError):
    """404 — the resource the request named does not exist.

    A misspelled name, a resource someone else already deleted, or an API key
    scoped to a different project than the one that owns the resource all
    produce this. When you only want to know whether an index is there,
    :meth:`~pinecone.client.indexes.Indexes.exists` is clearer than catching
    this.

    .. note::
       A ``404`` is not proof of absence everywhere.
       :meth:`~pinecone.client.restore_jobs.RestoreJobs.describe` answers
       ``404`` for any failure to read the restore-job store, so there it
       means "could not produce this job", not "no such job" — do not key
       control flow on it.
    """

    def __init__(
        self,
        message: str = "Resource not found",
        status_code: int = 404,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class ConflictError(ApiError):
    """409 — the request conflicts with the resource's current state.

    Creating an index, collection, or backup under a name that is already
    taken is the common case. Guard the create with
    :meth:`~pinecone.client.indexes.Indexes.exists`, or catch this and treat
    it as a no-op when concurrent callers make the check pointless.
    """

    def __init__(
        self,
        message: str = "Resource conflict",
        status_code: int = 409,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class UnauthorizedError(ApiError):
    """401 — the request carried no usable credential.

    The API key was missing, malformed, or has been deleted, or an
    :class:`~pinecone.admin.Admin` client's OAuth2 credentials were rejected.
    Nothing about the request itself will fix it and retrying will not help:
    supply a valid credential. Check ``PINECONE_API_KEY`` first when you did
    not pass ``api_key`` explicitly.
    """

    def __init__(
        self,
        message: str = "Invalid or missing API key",
        status_code: int = 401,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class ForbiddenError(ApiError):
    """403 — the credential is valid but the operation is not permitted.

    Three causes account for most of these:

    - The key's roles do not cover the operation.
    - A quota on the project or organization has been reached.
    - A protection setting on the resource forbids it. Deletion protection
      makes :meth:`~pinecone.client.indexes.Indexes.delete` answer ``403``
      until you turn it off with
      :meth:`~pinecone.client.indexes.Indexes.configure`.

    Retrying never helps. ``message`` carries the server's explanation, which
    is what distinguishes the three.
    """

    def __init__(
        self,
        message: str = "Forbidden",
        status_code: int = 403,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class PaymentRequiredError(ApiError):
    """402 — the organization's billing state blocks the operation.

    Raised where the control plane gates resource creation on payment, notably
    :meth:`~pinecone.admin.projects.Projects.create` and
    :meth:`~pinecone.admin.api_keys.ApiKeys.create`, which need the
    organization to have an active payment method or a plan that permits the
    request.

    Retrying will not help: you or an organization owner has to resolve the
    billing state first. ``message`` carries the server's explanation
    verbatim, so it is the authoritative description of what needs fixing.
    """

    def __init__(
        self,
        message: str = "Payment required",
        status_code: int = 402,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class FailedPreconditionError(ApiError):
    """412 — the target resource is not in a state that permits the request.

    The request was well-formed. This is the dominant admin failure class:
    deleting a project or organization that still owns resources, or deleting
    a backup with a restore job still in flight, all answer 412.

    The precondition is usually satisfiable — delete the blocking resources, or
    wait for the in-flight operation to finish, then retry. ``message`` carries
    the server's explanation verbatim and typically names the specific resources
    or job ids that are in the way.

    An index data-plane ``FAILED_PRECONDITION`` status raises it on both
    transports, such as deleting a namespace an alias still points at
    (``reason`` ``NAMESPACE_TARGETED_BY_ALIAS``). Its ``status_code`` is 412 over
    gRPC and from the documents API, and 400 from the other REST endpoints.

    A resource that the SDK's API version can't describe also raises it, with
    ``reason`` ``RESOURCE_INCOMPATIBLE_WITH_API_VERSION``. To find the SDK release
    that can, look up ``typed_details.minimum_api_version`` in
    `API versions by SDK release <https://sdk.pinecone.io/python/reference/api-versions.html>`__.

    A document search raises it for one of two reasons, which only ``message``
    tells apart. If the message says rank fusion is not enabled, the search set
    ``fusion`` where rank fusion is off, and waiting or retrying does not clear it.
    Search without ``fusion`` and without clause aliases, using one ``score_by``
    clause or only ``text`` and ``query_string`` clauses.

    A Dedicated index scaling up from zero replicas raises it too. That one clears,
    so retry once describing the index reports ``read_capacity.status.state`` as
    ``"Ready"``. A Dedicated index set to zero replicas instead rejects searches
    with an :exc:`ApiError` that lasts until you scale it up.
    """

    def __init__(
        self,
        message: str = "Precondition failed",
        status_code: int = 412,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class PayloadTooLargeError(ApiError):
    """413 — the request body is over the size the server accepts.

    The cap is on the encoded body, not on a count of items, so a count that
    fits one time can exceed it the next when the items are larger. The
    request was well-formed and a retry unchanged answers ``413`` again; send
    fewer items per request.

    A batch of one that still raises this cannot be shrunk further. Only the
    REST clients raise it; the gRPC transport reports an oversize message with
    its own status.

    The class keys on the status code alone. A proxy in front of the service
    rejects the largest bodies with a bare ``413`` and no JSON error code, so
    ``code`` may be ``None`` and ``body`` may be ``None`` here.

    Examples:
        >>> from pinecone import ApiError, PayloadTooLargeError
        >>> exc = PayloadTooLargeError("Request body is too large")
        >>> exc.status_code, isinstance(exc, ApiError)
        (413, True)
    """

    def __init__(
        self,
        message: str = "Payload too large",
        status_code: int = 413,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class RateLimitError(ApiError):
    """429 — the request was throttled.

    Check ``reason`` first. ``MONTHLY_LIMIT_EXCEEDED`` means a monthly quota
    is spent: no retry succeeds until it resets, so the SDK raises it on the
    first response without retrying.

    Any other ``429``, including one whose body names no reason, is retried
    with backoff under the client's retry settings. The SDK raises it once
    those retries run out, or at once if retries are turned off or ``429`` is
    not in ``RetryConfig.retryable_status_codes``.

    A ``429`` whose body cannot be read is retried the same way. When no retry
    is left, it raises ``PineconeConnectionError`` instead, or
    ``PineconeTimeoutError`` if reading the body timed out. Wait before
    sending it again.

    ``retry_after`` is how long the server asked you to wait, in seconds. It
    is set only over REST, from a ``Retry-After`` response header holding a
    non-negative number of seconds. It is ``None`` when that header is
    absent, holds an HTTP date, or holds anything else, and always over gRPC,
    so choose your own wait when it is ``None``.

    .. seealso::
       `Retries and resilience <https://sdk.pinecone.io/python/guides/retries.html>`__
       — what the SDK retries by default and how to
       change it.
    """

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        status_code: int = 429,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
        retry_after: float | None = None,
    ) -> None:
        self.retry_after = retry_after
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class ServiceError(ApiError):
    """5xx — the server failed to handle a well-formed request.

    Nothing about the request needs changing. The SDK already retries the
    common 5xx statuses, so one reaching your code means the retry budget was
    spent — back off further before trying again. A 5xx outside the retryable
    set arrives on the first attempt instead.

    Read ``status_code`` to tell the two apart, and quote ``request_id`` if
    the failure persists.

    .. seealso::
       `Retries and resilience <https://sdk.pinecone.io/python/guides/retries.html>`__
       — which statuses are retried by default.
    """

    def __init__(
        self,
        message: str = "Internal server error",
        status_code: int = 500,
        body: dict[str, Any] | None = None,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            body=body,
            reason=reason,
            headers=headers,
            code=code,
            error_code=error_code,
            request_id=request_id,
            details=details,
        )


class IndexInitFailedError(PineconeError):
    """An index entered ``InitializationFailed`` while the SDK waited for it.

    Only a call that polls for readiness raises this —
    :meth:`~pinecone.client.indexes.Indexes.create` and
    :meth:`~pinecone.client.indexes.Indexes.create_for_model` do so unless you
    pass ``timeout=-1`` to return immediately. The index exists but will never
    become ready: delete it and create again, changing the deployment if that
    is what failed. ``index_name`` is the index that failed.
    """

    def __init__(self, index_name: str) -> None:
        super().__init__(f"Index '{index_name}' entered InitializationFailed state")
        self.index_name = index_name


class IndexTerminatedError(PineconeError):
    """An index reached a terminal state while the SDK waited for it.

    The terminal states are ``Failed``, ``Terminating`` and ``Disabled``.
    ``Failed`` means the index broke and will not become ready; the other two
    mean something outside this call deleted or disabled the index mid-wait.
    Either way, waiting longer cannot succeed.

    ``name`` and ``state`` say which index and which state;
    :meth:`~pinecone.client.indexes.Indexes.describe` confirms whether it
    still exists.

    The server can report a ``Disabled`` index as ready. The wait then
    returns that index as the server reports it, without raising; check
    ``status.state`` if a disabled index matters to you.
    """

    def __init__(self, name: str, state: str) -> None:
        super().__init__(
            f"Index '{name}' entered terminal state '{state}'. "
            f"Check status with pc.indexes.describe(name='{name}')."
        )
        self.name = name
        self.state = state


class PineconeTimeoutError(PineconeError, TimeoutError):
    """An operation exceeded its timeout.

    Common causes include:

    - A request exceeded the client's request timeout.
    - A gRPC server sent ``DEADLINE_EXCEEDED``. REST reports this as a 504
      :exc:`ServiceError`.
    - A readiness wait exceeded the ``timeout`` you passed.

    For a timed-out readiness wait, describe the resource to check its status.
    For gRPC ``DEADLINE_EXCEEDED``, set a longer request timeout if you retry.

    Multiply inherits from Python's built-in :class:`TimeoutError` so that
    ``except TimeoutError`` blocks in caller code catch SDK timeouts without
    having to import a Pinecone-specific class. This is the same pattern used
    by :class:`PineconeValueError` (extends :class:`ValueError`).

    Args:
        message: Description of what timed out.
        response: Partial result, when the timeout interrupted a bulk operation
            that had already applied some of its work. Carrying it means the
            caller can tell what landed instead of having to re-send everything;
            ``response.failed_items`` is what remains. ``None`` for timeouts with
            nothing partial to report.
    """

    def __init__(self, message: str, *, response: Any | None = None) -> None:
        self.response = response
        super().__init__(message)


class PineconeConnectionError(PineconeError):
    """The connection failed, or over gRPC the server reported itself unavailable.

    Covers DNS failures, refused connections, and read or write errors.
    Check DNS, egress rules, and proxy settings when diagnosing a network failure.

    Over gRPC this error can also mean the server sent ``UNAVAILABLE``.
    REST reports this as a 503 :exc:`ServiceError`. You can retry later.

    ``__cause__`` holds the underlying failure: the ``httpx`` transport error
    over REST, or over gRPC a builtin :exc:`ConnectionError` naming the
    transport error beneath the status, such as a refused connection.
    ``grpc_status`` is ``"UNAVAILABLE"`` when the gRPC transport raised the
    error and ``None`` over REST.
    """

    grpc_status: str | None = None


class PineconeValueError(PineconeError, ValueError):
    """An argument had the right type but an unusable value.

    The SDK's own validation raises this before the request goes out, so
    nothing was created or changed. Fix the argument the message names.

    ``path`` locates the offending field when the raiser supplied one, and
    ``str(exc)`` then prefixes the message with ``at <path>:``. Also derives
    from :class:`ValueError`, so an ``except ValueError`` already in your code
    catches it.

    Examples:
        >>> from pinecone import PineconeValueError
        >>> print(PineconeValueError("dimension must be positive", "fields.your_vector"))
        at fields.your_vector: dimension must be positive
    """

    def __init__(self, message: str, path: str | None = None) -> None:
        self.path = path
        super().__init__(message)

    def __str__(self) -> str:
        try:
            if isinstance(self.path, str) and self.path:
                return f"at {self.path}: {self.message}"
            return self.message
        except Exception:
            return self.message if isinstance(self.message, str) else super().__str__()


class PineconeTypeError(PineconeError, TypeError):
    """An argument was of a type the SDK cannot use.

    Raised before the request goes out, so nothing was created or changed.
    Passing a keyword that this SDK version removed produces this too,
    with a message naming the current argument to use instead.

    When the failure is a value that will not JSON-encode, in a request body
    or in a document's ``to_json()``, ``path`` locates it —
    ``records[2].your_vector`` — which is the part worth reading on a bulk
    call. ``str(exc)`` prefixes the message with ``at <path>:``. Also derives
    from :class:`TypeError`.
    """

    def __init__(self, message: str, path: str | None = None) -> None:
        self.path = path
        super().__init__(message)

    def __str__(self) -> str:
        try:
            if isinstance(self.path, str) and self.path:
                return f"at {self.path}: {self.message}"
            return self.message
        except Exception:
            return self.message if isinstance(self.message, str) else super().__str__()


class PineconeRuntimeError(PineconeError, RuntimeError):
    """An operation could not run in the SDK's current state.

    For example, an optional dependency the method needs is not installed,
    such as ``pandas`` for ``upsert_from_dataframe``, or a model object has no
    client to send its request through. The message names the cause.

    Also derives from :class:`RuntimeError`, so an ``except RuntimeError``
    already in your code catches it.
    """


class ResponseParsingError(PineconeError):
    """The response arrived but the SDK could not decode it.

    The request succeeded, so this is not a failure you can fix by changing
    it. The usual cause is a response carrying a shape this SDK version does
    not model — a new deployment type or read-capacity mode, for instance —
    which an SDK upgrade resolves.

    ``cause`` holds the underlying deserialization error, and ``str(exc)``
    appends it, so the message already names the field that would not decode.
    Wrapping it this way is what lets an ``except PineconeError`` block catch
    a decode failure at all.
    """

    def __init__(self, message: str, cause: Exception | None = None) -> None:
        self.cause = cause
        super().__init__(message)

    def __str__(self) -> str:
        try:
            if self.cause is None:
                return self.message
            cause_name = type(self.cause).__name__
            try:
                cause_str = str(self.cause)
            except Exception:
                cause_str = "<unrenderable>"
            return f"{self.message} (caused by {cause_name}: {cause_str})"
        except Exception:
            return self.message if isinstance(self.message, str) else super().__str__()


class IncompatibleResourceWarning(UserWarning):
    """A list response left out resources this API version can't describe.

    A resource created with features a newer API version added still exists
    in the project, but this SDK's API version cannot represent it, so list
    results leave it out. The skipped resources are on the result's
    ``incompatible`` attribute, each with the API versions that can describe
    it.

    Emitted once per resource type (indexes, collections, backups, restore
    jobs, backup schedules) per process, the first time a list response
    includes one. Changing the warning filters lets it show again, as with
    Python's own once-only warnings. Silence it with
    ``warnings.simplefilter("ignore", IncompatibleResourceWarning)``, or make
    every such list call raise with
    ``warnings.simplefilter("error", IncompatibleResourceWarning)``.

    Examples:
        >>> import warnings
        >>> from pinecone import IncompatibleResourceWarning
        >>> warnings.simplefilter("ignore", IncompatibleResourceWarning)
    """


# Backwards-compatible alias — most validation is value validation
ValidationError = PineconeValueError  # Deprecated: use PineconeValueError instead

# ---------------------------------------------------------------------------
# Legacy name aliases — :meta private:
# New code should use the canonical names above.
# ---------------------------------------------------------------------------

# Backcompat alias, :meta private:
PineconeException = PineconeError
# Backcompat alias, :meta private:
PineconeApiException = ApiError
# Backcompat alias, :meta private:
NotFoundException = NotFoundError
# Backcompat alias, :meta private:
UnauthorizedException = UnauthorizedError
# Backcompat alias, :meta private:
ForbiddenException = ForbiddenError
# Backcompat alias, :meta private:
ServiceException = ServiceError
# Backcompat alias, :meta private:
RateLimitException = RateLimitError
# Backcompat alias, :meta private:
PineconeConfigurationError = PineconeValueError
# Backcompat alias, :meta private:
PineconeProtocolError = PineconeError
# Backcompat alias, :meta private:
PineconeApiTypeError = PineconeTypeError
# Backcompat alias, :meta private:
PineconeApiValueError = PineconeValueError
# Backcompat alias, :meta private:
PineconeApiAttributeError = PineconeError
# Backcompat alias, :meta private:
PineconeApiKeyError = PineconeError
# Backcompat alias, :meta private:
ListConversionException = PineconeError
