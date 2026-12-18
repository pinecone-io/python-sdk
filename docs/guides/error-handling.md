# Error handling

Every exception the SDK defines derives from `PineconeError`, so `except PineconeError`
is the one blanket catch, and it is the right catch for anything that reaches the
network.

It is not the catch for calling the SDK wrongly. A misspelled or unsupported keyword
argument fails the call before anything is sent, with the argument named:

```
PineconeTypeError: Index() got unexpected keyword arguments: ['retry_config']
```

Depending on the method, that error is a built-in `TypeError`, a `PineconeTypeError`,
or, for the assistants methods that accept 9.x parameter aliases, a
`PineconeValueError`. These are programming mistakes that fail on the first call, so
catch them in your tests, not in an `except` block.

Every class below is importable from the package root or from `pinecone.errors`;
the two paths reach the same class.

```python
from pinecone import NotFoundError
from pinecone.errors import NotFoundError  # same class
```

## Exception hierarchy

```
PineconeError
├── ApiError                      # the server answered with an HTTP error status
│   ├── UnauthorizedError         # 401
│   ├── PaymentRequiredError      # 402
│   ├── ForbiddenError            # 403
│   ├── NotFoundError             # 404
│   ├── ConflictError             # 409
│   ├── FailedPreconditionError   # 412
│   ├── PayloadTooLargeError      # 413
│   ├── RateLimitError            # 429
│   └── ServiceError              # 5xx
├── PineconeValueError            # also a built-in ValueError
├── PineconeTypeError             # also a built-in TypeError
├── PineconeRuntimeError          # also a built-in RuntimeError
├── PineconeConnectionError       # no answer, or gRPC UNAVAILABLE
├── PineconeTimeoutError          # also a built-in TimeoutError
├── ResponseParsingError          # the answer arrived and could not be decoded
├── IndexInitFailedError          # a polled index entered InitializationFailed
└── IndexTerminatedError          # a polled index entered Failed, Terminating or Disabled
```

Four of these multiply inherit from a Python built-in, which changes what your
existing handlers catch:

| Class | Also inherits | Consequence |
|-------|---------------|-------------|
| `PineconeValueError` | `ValueError` | An existing `except ValueError` already catches SDK validation failures |
| `PineconeTypeError` | `TypeError` | An existing `except TypeError` already catches them, alongside bare `TypeError`s |
| `PineconeRuntimeError` | `RuntimeError` | An existing `except RuntimeError` already catches it, such as when `pandas` is missing for `upsert_from_dataframe` |
| `PineconeTimeoutError` | `TimeoutError` | An existing `except TimeoutError` already catches SDK timeouts |

The inheritance runs one way only. `except PineconeError` does not catch a plain
`ValueError` or `TimeoutError` raised by something else in your stack.

A status the SDK has no subclass for, such as the `400` the server returns for a
request it rejects as malformed, raises `ApiError` itself. Catch `ApiError` if you want
every server-side failure; catch a subclass to single one out.

Full API reference, including each class's attributes: {doc}`/reference/exceptions`.

## Who raises what

The SDK runs a few cheap argument checks before sending a request. The server
validates everything else and reports a rejection as an `ApiError`:

| Raised by | Class | Cause |
|-----------|-------|-------|
| The SDK, before the request | `PineconeValueError` | An argument's value is unusable, such as an empty name, two mutually exclusive arguments passed together, a NaN or infinite float in a request body, or a request body nested too deep to encode |
| The SDK, before the request | `PineconeTypeError` | An argument has the wrong type, such as non-dict metadata or a request body value of a type that cannot be JSON-encoded |
| The transport | `PineconeConnectionError` | DNS failure, connection refused, TLS failure, or a reset mid-stream: the request never got an answer. Over gRPC, also an `UNAVAILABLE` status the server sent |
| The transport or a readiness wait | `PineconeTimeoutError` | A request deadline elapsed, a gRPC server sent `DEADLINE_EXCEEDED`, or a call that waits for an index or assistant to become ready or be deleted ran past its `timeout` |
| The server | `ApiError` and its subclasses | The request reached Pinecone and came back with an error status |
| The SDK, after the response | `ResponseParsingError` | The response arrived but did not decode into the expected shape |

`PineconeConnectionError` and `PineconeTimeoutError` can come out of any method
that talks to Pinecone. No method's own documentation repeats them, because the
answer is the same everywhere: the call did not complete, and whether the write
landed is unknown.

## Catching specific errors

```python
from pinecone import Pinecone
from pinecone.errors import (
    NotFoundError,
    ConflictError,
    UnauthorizedError,
    ForbiddenError,
    PaymentRequiredError,
    FailedPreconditionError,
    PayloadTooLargeError,
    RateLimitError,
    ServiceError,
    PineconeConnectionError,
    PineconeTimeoutError,
)

pc = Pinecone()

try:
    pc.indexes.describe("nonexistent-index")
except NotFoundError:
    print("Index does not exist")
except ConflictError:
    print("Operation conflicts with current state")
except UnauthorizedError:
    print("Invalid or missing API key")
except ForbiddenError:
    print("API key lacks permission for this operation")
except PaymentRequiredError as exc:
    print(f"Billing blocks this operation: {exc.message}")
except FailedPreconditionError as exc:
    print(f"Resource is not in a state that permits this: {exc.message}")
except PayloadTooLargeError:
    print("Request body over the size cap; send fewer items per request")
except RateLimitError:
    print("Rate limited; backing off before retrying")
except ServiceError as exc:
    print(f"Server error {exc.status_code}: {exc.message}")
except PineconeConnectionError:
    print("Network error; check your connection")
except PineconeTimeoutError:
    print("Request timed out")
```

Order matters: an `except ApiError` placed before the status-specific clauses catches
those statuses first, so the specific clauses never run.

## ApiError attributes

`ApiError` and every subclass carry structured context. The attributes mirror the
API's error object:

| Attribute | Type | Description |
|-----------|------|-------------|
| `status_code` | `int` | The HTTP status the server returned |
| `message` | `str` | The server's own error message, already unwrapped from the response body |
| `body` | `dict \| None` | The parsed JSON response body, or `None` when the body was not JSON |
| `headers` | `dict \| None` | Response headers |
| `code` | `str \| None` | The server's machine-readable error code, when the body carries one |
| `reason` | `str \| None` | The exact cause, such as `"TOO_MANY_DOCUMENTS"`, when the server names one; only some errors do |
| `details` | `dict \| None` | Machine-readable facts that go with `reason`, when the server sends them as a JSON object. Any other shape, such as a list, reads `None` and stays in `body["error"]["details"]` |
| `typed_details` | `ErrorDetails \| None` | The documented keys of `details` as typed attributes; `None` when there are no details |
| `request_id` | `str \| None` | Request ID, for correlating with Pinecone support |

`error_code` is the older name for `code` and returns the same value; it is kept so
code that reads `error_code` keeps working. Before 11.0, `reason` held the HTTP
reason phrase; `http.HTTPStatus(exc.status_code).phrase` gives that phrase.
{doc}`/migration/v11-error-fields` covers the change.

`str(exc)` renders the ones that matter: `[404 NOT_FOUND] message (request_id: ...)`,
with `(reason: ..., details: ...)` after the message when the server sends them.

```python
from pinecone.errors import ApiError

try:
    pc.indexes.describe("my-index")
except ApiError as exc:
    print(exc.status_code)
    print(exc.message)
    print(exc.request_id)
```

You do not need to read `exc.body["error"]["message"]` yourself; `exc.message` already
holds it. Reach for `body` only for fields the SDK does not lift
out.

### Branching on the reason

Branch on `code`, and on `reason` where it is set, never on the message
text. `ErrorReason` names the reasons the API documents, except those of the
namespace-alias endpoints; its members are strings, so they compare equal to
`reason`.

Compare `reason` to a plain string for a reason it doesn't name. New
reasons may be added, so treat a value you don't recognize as if `reason` were
`None` and act on `code`.

```python
from pinecone import ErrorReason, FailedPreconditionError

try:
    pc.indexes.describe("movie-recommendations")
except FailedPreconditionError as exc:
    if exc.reason == ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION:
        details = exc.typed_details
        if details is not None and details.minimum_api_version is not None:
            print("Use API version", details.minimum_api_version, "or later")
    else:
        raise
```

`typed_details` reads `api_version`, `minimum_api_version`, `preview_api_version`,
`limit_documents`, `actual_documents`, `field`, and `model`; each is `None` when the key
is absent or not of the documented type. The integer attributes also read a string of
decimal digits, as a gRPC `ErrorInfo` sends them. Read `details` for any other key.

For gRPC and REST index data errors, `code` is the gRPC status name. An
undefined numeric code appears as `"UNKNOWN"`. Treat unfamiliar codes as
`"UNKNOWN"` in your application.

The first `google.rpc.ErrorInfo` supplies `reason` and `details` on both
transports. For example, creating a namespace with an alias's name sets
`reason` to `NAME_IN_USE_BY_ALIAS`. Error metadata values are strings.

Without an `ErrorInfo` entry, both fields are `None`.

Most gRPC statuses raise the same class as REST. For example,
`FAILED_PRECONDITION` raises `FailedPreconditionError`, `ABORTED` raises
`ConflictError`, and `RESOURCE_EXHAUSTED` raises `RateLimitError`. See
{doc}`/migration/v11-error-fields` for the full table.

| gRPC status | gRPC exception | REST equivalent |
|---|---|---|
| `UNAVAILABLE` | `PineconeConnectionError` | `ServiceError` (503) |
| `DEADLINE_EXCEEDED` | `PineconeTimeoutError` | `ServiceError` (504) |

The SDK skips automatic retry for gRPC `DEADLINE_EXCEEDED`. For REST, it
retries 504 responses under the default retry policy.

Deleting a namespace that an alias still points at raises
`FailedPreconditionError` with `reason` set to `NAMESPACE_TARGETED_BY_ALIAS`.
Its `status_code` is 412 over gRPC and the REST documents API, and 400 on
other REST endpoints.

`RateLimitError` adds one attribute of its own: `retry_after`, the response's
`Retry-After` header as a number of seconds. It is `None` when the header was
absent, negative, or an HTTP-date, which the SDK does not parse.

## Retry it, or give up

Whether an exception is worth a second attempt depends on its class, and for
`RateLimitError` on its `reason`, not on the call site:

| Class | Retry by hand? |
|-------|----------------|
| `PineconeConnectionError`, `PineconeTimeoutError` | Yes, but the write may already have landed |
| `RateLimitError` with `reason` `MONTHLY_LIMIT_EXCEEDED` | No. It keeps failing until the monthly limit resets or the plan changes |
| `RateLimitError` with any other `reason`, or none | Yes, after `retry_after` if it is set |
| `ServiceError` | Yes |
| `FailedPreconditionError` | Yes, once you satisfy the precondition; `message` names what is in the way. Not for a resource only a newer API version can describe: see {doc}`/migration/incompatible-resources`; nor for a document search whose `message` says rank fusion is not enabled. For that search, remove `fusion` and every clause `alias`, then search with one clause, or with only `text` and `query_string` clauses |
| `PayloadTooLargeError` | Only after shrinking the request; a bare retry answers 413 again |
| `ConflictError` | Only after resolving the conflict; a bare retry answers 409 again |
| `NotFoundError` | No, with one exception: see [When 404 does not mean "not found"](#when-404-does-not-mean-not-found) |
| `UnauthorizedError`, `ForbiddenError` | No. Fix the key or its permissions |
| `PaymentRequiredError` | No. An organization owner has to resolve the billing state |
| `PineconeValueError`, `PineconeTypeError` | No. The request was never sent; fix the argument |
| `ResponseParsingError` | No |

The SDK retries connection errors, timeouts, `429` and most `5xx` responses several times
before raising, so reaching one of them means those retries were spent and an
immediate re-call is unlikely to help. A `429` whose `reason` is
`MONTHLY_LIMIT_EXCEEDED` is the exception: it is raised on the first response. {doc}`/guides/retries` covers what the SDK
tried and how long it waited.

If you wrap a control-plane delete such as `pc.indexes.delete()` in your own retry
loop, treat `NotFoundError` as success: a retried delete answers 404 once the first
attempt has removed the resource.

## ConflictError when creating an index

If you call `pc.indexes.create()` and an index with that name already exists, the
server answers 409 and the SDK raises `ConflictError`. The idiomatic fix is to
guard the create call with `pc.indexes.exists()`:

```python
from pinecone import Pinecone

pc = Pinecone()

if not pc.indexes.exists("my-index"):
    pc.indexes.create(
        name="my-index",
        schema={"fields": {"your_vector": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}},
        deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
    )
```

`exists()` returns `True` if an index with that name is present, `False` otherwise.

When several callers can race between the check and the create, catch `ConflictError`
and treat it as a no-op:

```python
from pinecone import Pinecone
from pinecone.errors import ConflictError

pc = Pinecone()

try:
    pc.indexes.create(
        name="my-index",
        schema={"fields": {"your_vector": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}},
        deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
    )
except ConflictError:
    pass  # index already exists, nothing to do
```

## When 404 does not mean "not found"

`pc.restore_jobs.describe()` can answer 404 for a transient server-side failure, not
only for a job that does not exist, so `NotFoundError` from that call means "could not
produce this job". Retry before you give up on the job, delete local state, or report
the restore as gone. Do not match on the message text either: a job whose target index
was deleted also answers 404, with a different message.

```python
from pinecone.errors import NotFoundError

try:
    job = pc.restore_jobs.describe(job_id="rj-abc123")
except NotFoundError:
    # Possibly transient. Retry before concluding the job is gone.
    ...
```

## Retries

The SDK retries transient failures automatically, on every HTTP method, before
raising anything. Bulk operations also lower their concurrency when a host pushes
back.

What is retried, how long the backoff waits, what is configurable, and what to do
in a multi-process fan-out: {doc}`/guides/retries`.

## Timeouts

The default request timeout is 30 seconds. Pass `timeout` to the `Pinecone`
constructor to change the client-wide default:

```python
pc = Pinecone(timeout=10.0)
```

Many methods also accept a per-request `timeout` that overrides the client default
for that call, and the bulk methods accept a `total_timeout` that bounds the whole
operation. `timeout` is the deadline for a single HTTP attempt and each retry gets a
fresh one, so a call can outlive its `timeout` several times over. {doc}`/guides/retries` covers `total_timeout`.

A `timeout` that elapses raises `PineconeTimeoutError`, which also inherits from
Python's built-in `TimeoutError`:

```python
except TimeoutError:
    # Catches PineconeTimeoutError as well
    ...
```

`PineconeTimeoutError` carries a `response` attribute, which is `None` for an
ordinary request timeout. On the bulk paths that raise instead of returning,
`upsert_from_dataframe(on_error="raise")` and the gRPC `upsert`, it holds the partial
result, and `response.failed_items` tells you what to re-send.
