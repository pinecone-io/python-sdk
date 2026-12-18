# 11.0: API errors carry `code`, `reason` and `details`

From 11.0, `ApiError` and its subclasses carry the API's error object as flat
attributes: `code`, `reason` and `details`, next to `message`, `status_code`,
`request_id`, `headers` and `body`. The API sends `reason` and `details` for some
errors, on the control plane and the index data plane.

The snippets run in order against one client:

```python
from pinecone import Pinecone

pc = Pinecone(api_key="your-api-key")
```

## `reason` is the server's reason, not the HTTP phrase

Over REST, 10.x put the HTTP reason phrase in `exc.reason`, such as `"Bad Request"`;
over gRPC it was always `None`. From 11.0 it holds the server's `error.reason`, such
as `"TOO_MANY_DOCUMENTS"`, and is `None` when the server sends none. If you logged
the phrase, build it from the status code:

```python
import http

from pinecone import ApiError

try:
    pc.indexes.describe("movie-recommendations")
except ApiError as exc:
    try:
        print(http.HTTPStatus(exc.status_code).phrase)  # "Not Found", what 10.x put in exc.reason
    except ValueError:
        print("")  # a status Python doesn't name, such as 499
    print(exc.reason)  # None, or the server's reason, such as "TOO_MANY_DOCUMENTS"
```

`str(exc)` now adds the reason and details when the server sends them:
`[400 INVALID_ARGUMENT] message (reason: TOO_MANY_DOCUMENTS, details: {...})`.
`repr(exc)` shows `code=` where it showed `error_code=`, and adds `reason=` and
`details=` when they are set.

## `code` is the new name for `error_code`

`exc.code` is the server's error code, such as `"INVALID_ARGUMENT"`.
`exc.error_code` still works: reading it returns `exc.code`, and assigning to it
sets `exc.code`. It is kept for backwards compatibility and emits no warning.

Constructors take `code=` or `error_code=`; passing both with different values
raises `PineconeValueError`. They also take a new `details=` keyword.

```python
from pinecone import ApiError

try:
    pc.indexes.describe("movie-recommendations")
except ApiError as exc:
    if exc.code == "NOT_FOUND":  # exc.error_code == "NOT_FOUND" also works
        ...
```

## New: `details` and `typed_details`

`exc.details` is the dict of machine-readable facts that goes with `reason`, or
`None`. It holds only a JSON object. A `details` value of another shape, such as a
list or a string, reads `None` and stays in `exc.body`, under
`["error"]["details"]` for a control-plane error.

`exc.typed_details` returns an `ErrorDetails`, which reads the documented keys as
typed attributes. A key that is missing or of the wrong type reads `None`. One
exception: an integer attribute also reads a whole-number float or a string of
decimal digits.

`ErrorReason` names the reasons the API documents, such as
`NAMESPACE_TARGETED_BY_ALIAS`, except those of the namespace-alias endpoints. Its
members are strings, so they compare equal to `exc.reason`. Compare `exc.reason`
to a plain string for a reason it doesn't name.

`catalog-v2` below is an index that API version 2026-10 can't describe.

```python
from pinecone import ErrorReason, FailedPreconditionError

try:
    pc.indexes.describe("catalog-v2")
except FailedPreconditionError as exc:
    if exc.reason == ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION:
        details = exc.typed_details
        if details is not None and details.minimum_api_version is not None:
            print("Use API version", details.minimum_api_version, "or later")
```

## Data-plane REST errors set `code`, `reason` and `details`

Index data-plane errors over REST arrive as a `google.rpc.Status` body: an integer
`code`, a `message` and a `details` list. In 10.x, `error_code` was `None` for them.
From 11.0:

- `code` is the gRPC name of that integer, such as `"ALREADY_EXISTS"` for `6`, as
  it is over gRPC.
- `reason` and `details` come from the first `google.rpc.ErrorInfo` in `details`.
- A number gRPC doesn't define reads as the body's `status` string when it has
  one, otherwise `"UNKNOWN"`, and stays in `body["code"]`.

A `FAILED_PRECONDITION` status (`9`) arrives with `status_code` 412 from the documents API
(`index.documents`), which already raised `FailedPreconditionError` in 10.x. Every other
REST endpoint sends it with `status_code` 400. That response now raises
`FailedPreconditionError` with `status_code` 400, where 10.x raised a plain `ApiError`;
`except ApiError` still catches it.

Deleting a namespace an alias points at raises `FailedPreconditionError` with
`code="FAILED_PRECONDITION"` and `reason="NAMESPACE_TARGETED_BY_ALIAS"` on both
transports; only `status_code` differs (400 over REST, on a document index too,
and 412 over gRPC).

## gRPC errors raise the same classes as REST

In 10.x, several gRPC statuses raised a bare `PineconeError` with no status code
or error code, and `RESOURCE_EXHAUSTED` raised a plain `ApiError`. From 11.0 each
status below raises the class the REST client raises for the same error, with
`code` set to the status name and, when the server attaches them, `reason` and
`details`:

| gRPC status | 10.x | 11.0 |
|-------------|------|------|
| `FAILED_PRECONDITION` | `PineconeError` | `FailedPreconditionError` (412; 400 from REST endpoints other than the documents API) |
| `ABORTED` | `PineconeError` | `ConflictError` (409) |
| `RESOURCE_EXHAUSTED` | `ApiError` (429) | `RateLimitError` (429) |
| `OUT_OF_RANGE` | `PineconeError` | `ApiError` (400) |
| `UNIMPLEMENTED` | `PineconeError` | `ServiceError` (501) |
| `DATA_LOSS` | `PineconeError` | `ServiceError` (500) |
| `CANCELLED`, other than a client timeout | `PineconeError` | `ApiError` (499) |

Deleting a namespace that an alias still points at is one `FAILED_PRECONDITION`
case: its `reason` is `"NAMESPACE_TARGETED_BY_ALIAS"`. A `CANCELLED` status from
the client's own timeout still raises `PineconeTimeoutError`. See
{doc}`/guides/error-handling` for the gRPC and REST exceptions for
`UNAVAILABLE` and `DEADLINE_EXCEEDED`.

Every new class subclasses `ApiError`, which subclasses `PineconeError`, so
`except PineconeError` and `except ApiError` still catch them. Code that checks
`type(exc) is PineconeError` or `type(exc) is ApiError` sees the change, and so
does a handler that catches `ApiError` before `PineconeError` and relies on these
gRPC statuses skipping it.

The gRPC channel still retries `UNAVAILABLE`, `RESOURCE_EXHAUSTED` and `ABORTED`
before raising, except a status whose reason is `MONTHLY_LIMIT_EXCEEDED`, which
raises at once.

In bulk results, `BatchError.retryable` works like this:

- It stays `True` for `ABORTED`, `CANCELLED` and `DATA_LOSS`, as in 10.x.
- It is now `False` for `FAILED_PRECONDITION`, `OUT_OF_RANGE` and
  `UNIMPLEMENTED`, which 10.x marked retryable: resending the same batch does not
  fix them.
- Over REST, a data-plane `ABORTED` (409) or `CANCELLED` (499) batch is now
  retryable too; 10.x left its `code` unset and marked it not retryable.

| 10.x | 11.0 |
|------|------|
| `exc.reason` (HTTP phrase) | `http.HTTPStatus(exc.status_code).phrase`, which raises `ValueError` for a status such as 499 |
| `exc.error_code` | `exc.code`; `exc.error_code` still works |
| no equivalent | `exc.reason`, `exc.details`, `exc.typed_details` (an `ErrorDetails`) |
| `repr(exc)` shows `error_code=` | shows `code=`, and `reason=` and `details=` when set |
| constructors take `error_code=` | take `code=` or `error_code=`, and `details=` |
| data-plane REST `exc.error_code` is `None` | `exc.code` is the gRPC code name |
| data-plane REST `FAILED_PRECONDITION` from endpoints other than the documents API raises `ApiError` (400) | raises `FailedPreconditionError` (400) |
| gRPC `FAILED_PRECONDITION`, `ABORTED`, `OUT_OF_RANGE`, `UNIMPLEMENTED`, `DATA_LOSS`, `CANCELLED` raise `PineconeError` | raise the REST-equivalent `ApiError` subclass (table above) |
| gRPC `RESOURCE_EXHAUSTED` raises `ApiError` | raises `RateLimitError` |
| bulk `BatchError.retryable` is `True` for gRPC `FAILED_PRECONDITION`, `OUT_OF_RANGE`, `UNIMPLEMENTED` | `False` |
| bulk `BatchError.retryable` is `False` for REST data-plane `ABORTED`, `CANCELLED` | `True`, as over gRPC |
