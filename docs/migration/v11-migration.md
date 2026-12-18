# Migrating to V11 and the 2026-10 Pinecone API

`11.0.0` moves the SDK to Pinecone API version `2026-10`. The API adds replica
autoscaling for dedicated read capacity and namespace aliases, and it reports the
indexes, collections, backups, backup schedules, and restore jobs that use features
`2026-10` can't represent. The SDK sends `X-Pinecone-Api-Version: 2026-10` on
every control-plane, data-plane, inference, admin, and Assistant request.

Setting `X-Pinecone-Api-Version` through `additional_headers` replaces that header
but not the request shapes: the SDK still sends `2026-10` bodies, such as
`read_capacity["dedicated"]["shards"]`. A client pinned to `2026-07` that way has
its create and configure calls with `Dedicated` read capacity rejected by the
server. Stay on `10.x` if you need `2026-07`.

Most code runs unchanged: `11.0.0` removes no public name or parameter.
[Code that breaks](#v11-what-breaks) lists the patterns that need a change.

The snippets run in order against one client, on these indexes:

- `support-tickets` is a document index on dedicated read capacity that
  autoscales between one and three replicas.
- `product-search` is a document index on dedicated read capacity with two shards
  and one replica. Its schema's dense vector field is `embedding`.
- `article-search` is an index created with the deprecated top-level `dimension=`
  and `metric=`, which the vector API (`query`, `upsert`) needs, so the gRPC
  snippets use it.

In a before/after pair, the before block is code written for `10.x`. A
`# SomeError: ...` comment directly under a statement shows the exception that
statement raises in `11.0.0`.

```python
from pinecone import Pinecone

pc = Pinecone(api_key="your-api-key")
index = pc.index("product-search")
```

(v11-what-breaks)=
## Code that breaks

The code that breaks follows the patterns below, grouped by area. Each links to
its section.

Other calls raise where they returned, or raise a different class. Examples are
a failed index during the readiness wait, a `RetryConfig` with a bad value, a
gRPC error status on a 2xx response, and an infinite timeout with `grpc=True`.
[Behavior changes](#v11-behavior-changes) lists every one.

(v11-breaks-errors)=
### Error handling

- Reading `ApiError.reason` for the HTTP reason phrase, such as `"Not Found"`. It
  now holds the server's reason, and is `None` when the server sends none. See
  [`ApiError.reason` is the server's reason](#v11-error-reason).
- Checking for an exact built-in `ValueError`, `TypeError`, or `RuntimeError`, or
  catching `PineconeError` before one. Argument and state errors such as an
  unexpected keyword argument now raise `PineconeValueError`, `PineconeTypeError`,
  or `PineconeRuntimeError`, which `except PineconeError` catches. See
  [Argument and state errors raise Pinecone classes](#v11-pinecone-error-classes).
- Telling gRPC errors apart by class. See
  [gRPC errors raise the same classes as REST](#v11-grpc-error-classes).
  - Over gRPC, `ABORTED`, `FAILED_PRECONDITION`, `RESOURCE_EXHAUSTED`, and other
    statuses now raise the class REST raises, such as `ConflictError` or
    `FailedPreconditionError`. `10.x` raised a bare `PineconeError` or a plain
    `ApiError`.
  - `except PineconeError` and `except ApiError` still catch them. A handler that
    catches `ApiError` first, or a `type(e) is PineconeError` check, takes a
    different branch.
- Catching `ForbiddenError` when a read capacity change collides with one still
  being applied. That collision now raises `ConflictError`. See
  [A read capacity change during another raises `ConflictError`](#v11-server-errors).
- Catching `PineconeTypeError` for a request body nested more than 254 levels
  deep. It now raises `PineconeValueError`. See
  [More requests are checked before they're sent](#v11-client-side-checks).

(v11-breaks-requests)=
### Requests checked before sending

- Passing a `Decimal`, `bytes`, or `timedelta` value to `documents.update` or in a
  documents `filter`, a `set` to `documents.update`, or a NaN or infinite float in
  a REST request body other than index create, configure, and
  `create_index_from_backup`. These raise before the request is sent. See
  [More requests are checked before they're sent](#v11-client-side-checks).
- Filtering documents with `$eq` on a `datetime` that a `10.x` update stored. A
  UTC `datetime` is now written with `+00:00` where `10.x` wrote `Z`, so the
  filter stops matching. See
  [More requests are checked before they're sent](#v11-client-side-checks).
- Checking `has_errors` after a batched upsert given a bad `timeout=`. The call
  now raises before sending anything. See
  [More requests are checked before they're sent](#v11-client-side-checks).
- Calling `configure(schema=...)` with a `semantic_text` field under a name the
  index's field doesn't have. It now raises `PineconeValueError` before sending;
  `10.x` let the server rename the field. See
  [More requests are checked before they're sent](#v11-client-side-checks).

(v11-breaks-responses)=
### Index descriptions and list results

- Reading `read_capacity.dedicated.manual.replicas` on an index that autoscales.
  `manual` is `None` there, so the read raises `AttributeError`. See
  [Describing an autoscaled index](#v11-autoscaled-index).
- Catching `ResponseParsingError` when describing an index whose read capacity
  mode or `deployment_type` this SDK doesn't know. Describe now succeeds with
  `read_capacity` or `deployment` set to `None`, so reading through it, as in
  `.read_capacity.mode`, raises `AttributeError`. See
  [Values this SDK version doesn't know read as `None`](#v11-unknown-values).
- Treating `ListNamespacesResponse.total_count` as always a number. It is `None`
  when the server doesn't report a count. See
  [A namespace listing may not report a count](#v11-namespace-count).

(v11-breaks-clients)=
### Clients, gRPC, and retries

- Using a client after `close()` or after its `with` block ends, or catching
  `RuntimeError` from such a call. It now raises `PineconeError`. See
  [A closed client stays closed](#v11-closed-clients).
- Setting a short `Pinecone(timeout=...)` and using `pc.index(..., grpc=True)`. The
  gRPC index now uses that timeout. See
  [A gRPC index takes the client's settings](#v11-grpc-settings).
- Relying on `None` metadata values being dropped over gRPC. The server now
  rejects them. See [`None` in gRPC metadata is rejected](#v11-grpc-none-metadata).
- Retrying failed bulk batches by `BatchError.retryable`. See
  [gRPC errors raise the same classes as REST](#v11-grpc-error-classes)
  and [A spent monthly quota isn't retried](#v11-monthly-limit).
  - It is now `False` for gRPC `FAILED_PRECONDITION`, `OUT_OF_RANGE`, and
    `UNIMPLEMENTED`, and for a 429 whose reason is `MONTHLY_LIMIT_EXCEEDED`.
  - It is now `True` for a REST `ABORTED` or `CANCELLED`.
- Counting on `start_import` to retry a read timeout, a dropped connection, or a
  408, 500, 502, or 504. Those now raise on the first attempt, because the request
  may have reached the server. See
  [`start_import` isn't retried once the request may have arrived](#v11-start-import-retry).

(v11-breaks-values)=
### Values the SDK no longer checks

- Passing an `embed` key to `create_for_model` that the server doesn't accept,
  such as `"dimension": 0`. `10.x` dropped keys it didn't know; `11.0.0` sends
  them, and the server rejects the ones it doesn't accept with an `ApiError`. See
  [`create_for_model` sends every `embed` key](#v11-create-for-model-embed).
- Catching `PineconeValueError` for one of the values below that the SDK didn't
  know. `11.0.0` sends the value as written, so the server's refusal raises
  `ApiError` instead. See [Values this SDK doesn't list are sent](#v11-open-values).
  - A `deletion_protection`, `deployment_type`, legacy `metric` or `vector_type`,
    or API key role
  - A `score_by` clause `type`, a `list_models` filter, or an import `error_mode`
  - A role binding value, or an assistant region or operation filter
- Catching `ValueError` for one of those values that isn't a string, or
  `AttributeError` for an import `error_mode` that isn't one. It now raises
  `PineconeTypeError`. See [Values this SDK doesn't list are sent](#v11-open-values).

(v11-breaks-admin)=
### Admin API

- Relying on `admin.projects.exists()` returning `True` when the lookup fails. It
  now raises. See [`admin.projects.exists()` raises instead of guessing](#v11-projects-exists).
- Matching the message `"OAuth token request failed"`, or checking for a bare
  `ApiError`, when `Admin(...)` fails to get a token. It now raises the status
  class, such as `UnauthorizedError`, `ForbiddenError`, or `ServiceError`, with
  the server's message.
- Calling `admin.projects.delete_with_cleanup()` on a project that holds an index
  `2026-10` can't describe. It now deletes that index too, or raises
  `ForbiddenError` when the index has deletion protection on. See
  [`admin.projects.delete_with_cleanup()` deletes what lists leave out](#v11-delete-with-cleanup).

(v11-no-warning)=
### Changes with no warning

Many entries under [Behavior changes](#v11-behavior-changes) change a result, or
the class of an exception, without a warning to point you to them. Read these
first:

- If you use dedicated read capacity:
  - [Describing an autoscaled index](#v11-autoscaled-index)
  - [Shards moved out of the manual scaling block](#v11-shards-moved)
  - [A read capacity change during another raises `ConflictError`](#v11-server-errors)
- If you count or inventory indexes, collections, backups, backup schedules, or
  restore jobs:
  - [List calls can leave items out](#v11-list-omits-items)
  - [Values this SDK version doesn't know read as `None`](#v11-unknown-values)
  - [The last page of a list has a `None` token](#v11-last-page-token)
  - [A list with `limit` stops at the limit](#v11-paginator-limit)
- Before deleting a project:
  [`admin.projects.delete_with_cleanup()` deletes what lists leave out](#v11-delete-with-cleanup).

(v11-upgrade)=
## Upgrade the package

```sh
pip install --upgrade "pinecone>=11,<12"
```

Python 3.10 is still supported in `11.0.0`, and the runtime dependencies are
unchanged.

(v11-whats-new)=
## What's new

(v11-replica-autoscaling)=
### Replica autoscaling

Dedicated read capacity can now move its replica count between two bounds as read
load changes. Set `"scaling": "Auto"` and an `auto` block with `min_replicas` and
`max_replicas` wherever `read_capacity=` is accepted: `pc.indexes.create`,
`create_for_model`, `configure`, and `create_index_from_backup`, sync and async.

`ReadCapacityParams` types the dict for your editor; a plain dict works the same.
Describe reports the bounds as `ScalingConfigAuto`, and `status.current_replicas`
reports where the autoscaler is now.

```python
from pinecone import ReadCapacityParams

read_capacity: ReadCapacityParams = {
    "mode": "Dedicated",
    "dedicated": {"scaling": "Auto", "auto": {"min_replicas": 1, "max_replicas": 3}},
}
pc.indexes.configure("support-tickets", read_capacity=read_capacity)

rc = pc.indexes.describe("support-tickets").read_capacity
print(rc.dedicated.auto.min_replicas, rc.dedicated.auto.max_replicas)  # 1 3
print(rc.status.current_replicas)  # where the autoscaler is now
```

Changing only `node_type` or `shards` keeps the current scaling, bounds included.
Switching to `"scaling": "Manual"` with a `manual` block turns autoscaling off.
[Serverless indexes](../how-to/indexes/serverless.md) has the full how-to.

Replica autoscaling needs an organization enabled for it. For an organization
that isn't, the request raises `ForbiddenError`.
[Contact Pinecone support](https://support.pinecone.io) to request access.

(v11-additions)=
### Other additions

(v11-additions-documents)=
#### Documents and search

- Search results read by key: a `Document` from `documents.search` or
  `documents.fetch` supports `doc["title"]` and `"title" in doc` next to
  `doc.title`. Reading a field the document doesn't carry raises an
  `AttributeError` or `KeyError` that names the fields it has and, for a search
  match, points to `include_fields`. When the name looks like a typo of a field
  it has, the error suggests that field instead.

  ```python
  from pinecone import DenseVectorQuery

  results = index.documents.search(
      namespace="products",
      top_k=1,
      score_by=[DenseVectorQuery(field="embedding", values=[0.012, -0.087, 0.153])],  # 1536-dim vector
      include_fields=["title"],
  )
  match = results.matches[0]
  print(match["title"], "title" in match)  # Trail runner True
  ```

- `DocumentRecord(match.to_dict())` drops `_score`, so `index.documents.upsert`
  accepts the record when the match carries every field the schema requires.
- An integer larger than 2\*\*53 in magnitude in a document upsert or update
  emits a `UserWarning`. Pinecone stores document numbers as 64-bit floats, so such
  a value comes back rounded. Store it as a string to keep it exact.

  ```python
  embedding = [0.012, -0.087, 0.153]  # 1536-dim vector
  index.documents.upsert(
      namespace="orders",
      documents=[{"_id": "order-1", "embedding": embedding, "snowflake": 1789012345678901234}],
  )
  # UserWarning: documents[0].snowflake holds an integer larger than 2**53 in magnitude.
  index.documents.upsert(
      namespace="orders",
      documents=[{"_id": "order-1", "embedding": embedding, "snowflake": "1789012345678901234"}],
  )
  ```

- `egress_bytes` on the usage of vector query, fetch, fetch-by-metadata, and list
  responses, REST and gRPC, of `documents.search` and `documents.fetch`, and of
  `index.search`: the bytes the response was billed for, or `None` when the server
  doesn't report it. `query_namespaces` totals it across the namespaces it queried. A page from `documents.list(...).pages()` carries its usage,
  egress included, as `page.usage`.
- `SearchRecordsResponse.namespace` names the namespace that served an
  `index.search` call, or is `None` when the server doesn't report it.

(v11-additions-indexes)=
#### Indexes and read capacity

- `ReadCapacityParams`, `ReadCapacityDedicatedParams`, `ReadCapacityManualScaling`,
  and `ReadCapacityAutoScaling` type the `read_capacity=` dict. `ScalingConfigAuto`
  is the response model for the bounds, and `ReadCapacityDedicatedConfig.shards`
  holds the shard count (see [Shards moved](#v11-shards-moved)).
- `SemanticTextField.dimension` reports the width of a legacy integrated index's
  dense model, such as `1024`, and is `None` for a sparse model or when the index
  doesn't report one.
- `pc.indexes.list_incompatible()` and `pc.collections.list_incompatible()`, sync
  and async, return the indexes and collections `2026-10` can't describe, as a
  plain list, without a warning. List results also gain an `incompatible`
  attribute. See [List calls can leave items out](#v11-list-omits-items) and
  [Resources this API version can't describe](incompatible-resources.md).
- `create_index_from_backup(deployment=...)`, sync and async, restores into
  another region of the backup's cloud, in the shape `indexes.create` takes. Left
  out, the index is restored where the backup was taken.

(v11-additions-errors)=
#### Errors

- API errors carry the server's error object as `code`, `reason`, and `details`.
  [API errors carry code, reason and details](v11-error-fields.md) covers them in
  full; [`reason` changed meaning](#v11-error-reason).
  - `code` is the new name for `error_code`, which still works.
  - `typed_details` reads the documented `details` keys as an `ErrorDetails`.
  - `ErrorReason` names the documented reasons.
- Every SDK exception can be pickled, so an `ApiError` raised in a
  `ProcessPoolExecutor` worker reaches the parent instead of breaking the pool.
- `PineconeConnectionError.grpc_status` is `"UNAVAILABLE"` over gRPC and `None`
  over REST. Over gRPC, when a transport error lies underneath, `__cause__` holds a
  builtin `ConnectionError` naming it, such as a refused connection. Over REST,
  `__cause__` is the httpx transport error, as before.

(v11-additions-namespaces)=
#### Namespaces

- Namespace aliases: `index.namespace_aliases` on `Index`, `AsyncIndex`, and `GrpcIndex`
  creates, describes, updates (repoints), deletes and lists them. Point readers
  at an alias, load new data into another namespace, then move every reader to it with one
  `update` call. See [Serve reads from a stable
  name](../how-to/vectors/namespaces.md#serve-reads-from-a-stable-name-with-namespace-aliases).
- `timeout=` on `index.namespaces.create`, `describe`, `list`, and
  `list_paginated` of `Index` and `AsyncIndex`, and on the flat methods they
  replace, as `GrpcIndex` already had. `10.x` raised `TypeError` for it.

  ```python
  namespaces = index.namespaces.list_paginated(timeout=10)
  ```

(v11-additions-bulk)=
#### Bulk writes and imports

- A batched upsert halves a batch the server rejects as over its request size
  limit and resends each half: vector `upsert` with `batch_size` and
  `upsert_from_dataframe`, sync, async, and gRPC, and `documents.batch_upsert` on
  an index with integrated embedding. Those records now upsert instead of being
  reported as failed.
- `ImportModel.validation_result`, from `describe_import` and `list_imports`,
  counts the records that passed and failed validation in `import_successes` and
  `import_errors`. It is `None` until validation has run.

(v11-additions-models-admin)=
#### Models and admin

- `ModelInfo.modalities` lists the kinds of input a model accepts, such as
  `["text"]`, and `ModelInfo.supported_on` lists where it can be used, from
  `"standalone_inference"`, `"integrated_index"`, and `"document_index"`. Each is
  `None` when the server doesn't report it.
  `pc.inference.list_models(modality="text")` keeps only the models that accept
  that input. See [`ModelInfo.modality` is deprecated](#v11-modality-deprecated).
- `APIKeyModel.created_at`, and `UserModel.accounts`: one `UserAccount` per way the
  user can log in, of type `"sso"` or `"personal"`.

(v11-behavior-changes)=
## Behavior changes

These don't change any signature, but code that relies on the old behavior may need
an update.

(v11-list-omits-items)=
### List calls can leave items out

Under `2026-10`, the server leaves an index, collection, backup, backup schedule,
or restore job that uses a feature `2026-10` can't represent out of list results,
with no error. Code that counts or inventories them sees fewer items than exist.
`docs-v2` below is such an index.

**Before: `10.x`**

```python
index_count = sum(1 for _ in pc.indexes.list())  # under 11.0.0 this count leaves out indexes 2026-10 can't represent
# IncompatibleResourceWarning: Some indexes in this project use features that API version 2026-10 can't represent
```

**After: `11.0.0`**

```python
indexes = pc.indexes.list()
listed = sum(1 for _ in indexes)  # iterate first: incompatible fills in as pages are read
index_count = listed + len(indexes.incompatible)
print([entry.resource_id for entry in indexes.incompatible])  # ['docs-v2']
```

The list results of indexes, collections, backups, backup schedules, schedule
history, and restore jobs have an `incompatible` attribute. It names what the
server left out, with the API versions that can describe each one, and is an empty
list when nothing was left out.

- A paginator, such as the one `pc.indexes.list()` returns, fills it in as you
  iterate.
- A single page, such as `pc.backups.list()`, carries its own entries, and they
  count toward `limit`. So a page can hold fewer items than `limit`, or none,
  while `pagination.next` still points to more.
- `pc.indexes.list_incompatible()` and `pc.collections.list_incompatible()` return
  only the entries.

The first list response of each resource type that leaves something out emits
one `IncompatibleResourceWarning`, a `UserWarning`. Describing or configuring one
of these resources raises `FailedPreconditionError` with reason
`RESOURCE_INCOMPATIBLE_WITH_API_VERSION`. Deleting it works unless deletion
protection is on, which this API version can't turn off, and
`pc.indexes.exists()` returns `True` for it.

```python
pc.indexes.describe("docs-v2")
# FailedPreconditionError: [412 FAILED_PRECONDITION]
```

[Resources this API version can't describe](incompatible-resources.md) covers
bulk deletes, async, and turning the warning into an error.

(v11-autoscaled-index)=
### Describing an autoscaled index

For an index that autoscales, `read_capacity.dedicated.manual` is `None`, and the
bounds are in `read_capacity.dedicated.auto`. `10.x` had no `auto` block, so code
written for it reads `manual.replicas` without checking. An index switched to
autoscaling from the console or another SDK is reported this way too, so code you
didn't change can meet one.

**Before: `10.x`**

```python
dedicated = pc.indexes.describe("support-tickets").read_capacity.dedicated
replicas = dedicated.manual.replicas
# AttributeError: 'NoneType' object has no attribute 'replicas'
```

**After: `11.0.0`**

```python
rc = pc.indexes.describe("support-tickets").read_capacity
replicas = rc.status.current_replicas  # the live count, manual or autoscaled
if rc.dedicated.manual is not None:
    print("fixed at", rc.dedicated.manual.replicas)
elif rc.dedicated.auto is not None:
    print("autoscaling between", rc.dedicated.auto.min_replicas, "and", rc.dedicated.auto.max_replicas)
```

Nothing warns: the read raises only when it meets an autoscaled index. Check
`manual` for `None` before reading from it, and read the live replica count from
`status.current_replicas`. A `scaling` value this SDK doesn't know is reported as
given in `dedicated.scaling`; `manual` and `auto` are `None` unless the server
also sends one of those blocks.

(v11-shards-moved)=
### Shards moved out of the manual scaling block

`2026-10` sets and reports the shard count on the dedicated block,
`read_capacity["dedicated"]["shards"]`, because autoscaling changes replicas but
never shards. The `manual` block now holds only `replicas`.

**Before: `10.x`**

```python
pc.indexes.configure(
    "product-search",
    read_capacity={
        "mode": "Dedicated",
        "dedicated": {"scaling": "Manual", "manual": {"shards": 2, "replicas": 1}},
    },
)
# DeprecationWarning: read_capacity['dedicated']['manual']['shards'] is deprecated
```

**After: `11.0.0`**

```python
pc.indexes.configure(
    "product-search",
    read_capacity={
        "mode": "Dedicated",
        "dedicated": {"shards": 2, "scaling": "Manual", "manual": {"replicas": 1}},
    },
)
```

The old shape still works. The SDK sends it as the new shape, so both calls send the
same request, and emits one `DeprecationWarning` pointing at your line.

When both `dedicated.shards` and `manual.shards` are set, `dedicated.shards` wins
and the warning says so, so a block copied from an older describe response can't
undo a shard change. On `configure`, a `manual` block that held only `shards` is
dropped along with its `"scaling": "Manual"`, which keeps the index's current
scaling.

A `manual` block sent without `scaling` or an `auto` block is now sent with
`"scaling": "Manual"`, where `10.x` sent it unchanged. On an index that
autoscales, such a block switches it to manual scaling, with no warning.

On describe, `dedicated.shards` holds the count. `manual.shards` still reads the
same number for a manually scaled index, with no warning. An autoscaled index has
no `manual` block, so read `dedicated.shards` there.

`ScalingConfigManual.shards` is now typed `int | None`, so a type checker flags arithmetic on it.

```python
rc = pc.indexes.describe("product-search").read_capacity
print(rc.dedicated.shards)  # 2
print(rc.dedicated.manual.shards)  # 2, deprecated
```

(v11-open-values)=
### Values this SDK doesn't list are sent

`11.0.0` no longer checks the values below against a fixed list.
`10.x` raised `PineconeValueError` for a value outside its list and sent nothing.
`11.0.0` sends the value as written, and the server accepts it or answers with an
`ApiError`, so a value newer than this SDK goes through.

| Value | Call |
|---|---|
| `type` of a dict `score_by` clause | `index.documents.search()` |
| `type` and `vector_type` filters | `pc.inference.list_models()` |
| `deletion_protection`, `deployment_type`, legacy `metric` and `vector_type` | index create and configure calls |
| API key role (a role missing from `APIKeyRole`) | `admin.api_keys` |
| `error_mode`, sent lowercased | `start_import()` |
| role, resource type, and principal type of a role binding | `admin.role_bindings`, and the bindings passed to `admin.invites.create()` and `admin.service_accounts.create()` |
| assistant `region`, and the `operation_type` and `status` filters | `pc.assistants.create()` (and legacy `create_assistant()`), `pc.assistants.list_operations()` and `list_operations_page()` |

A value that isn't a string raises `PineconeTypeError` before sending, with a
message such as `role must be a string, got int`. `10.x` raised
`PineconeValueError` for it, or `AttributeError` for `error_mode`. Code that
catches `ValueError` around these calls misses the new class; catch
`PineconeError`, which covers both.

A blank `score_by` type, `list_models` filter, `error_mode`, role binding value,
assistant region, or operation filter is still refused before sending, with
`PineconeValueError`, and so is a dict `score_by` clause with no `type`. So is
the `str()` of a `VectorType` member as a `list_models` filter, such as
`"VectorType.DENSE"`, with the message
`vector_type got 'VectorType.DENSE', the str() of a VectorType member. Pass
VectorType.DENSE or its value 'dense'.`

```python
from pinecone import ApiError

try:
    pc.indexes.configure("product-search", deletion_protection="on")
except ApiError as e:  # 10.x: PineconeValueError, before any request
    print(e.status_code)  # 400
```

(v11-deprecated-vector-fields)=
### Deprecated vector fields count integrated embedding

On an index created with `create_for_model`, the deprecated `index.dimension`,
`index.metric`, and `index.vector_type` now read the index's `semantic_text`
field when it is the schema's only vector field, and `index.embed.dimension` and
`index.embed.vector_type` report the model's width and `"dense"`. `10.x` raised
`AttributeError` for all three and read both `embed` values as `None`. `docs` below is such an index, embedding its `body`
field with `llama-text-embed-v2`.

**Before: `10.x`**

```python
docs = pc.indexes.describe("docs")
try:
    dimension = docs.dimension  # 11.0.0: 1024; 10.x: AttributeError
except AttributeError:
    dimension = None
```

**After: `11.0.0`**

```python
docs = pc.indexes.describe("docs")
print(docs.dimension, docs.metric, docs.vector_type)  # 1024 cosine dense
print(docs.schema.fields["body"].dimension)  # 1024, without the deprecated accessor
```

Nothing warns: code that caught the `AttributeError` now gets a value. A sparse
model reports no dimension, so on its index `dimension` and `vector_type` still
raise `AttributeError`, and `metric` reads the field's metric when the server
reports one.

(v11-modality-deprecated)=
### `ModelInfo.modality` is deprecated

`2026-10` reports a list, `modalities`, instead of one `modality`. `modality`
still reads one value, with no warning, taken from that list: `"text"` when the
list includes it, otherwise its only entry, otherwise `None`. A model that
accepts text and images reads `"text"`, so test the list for the input you send.

**Before: `10.x`**

```python
info = pc.inference.get_model(model="llama-text-embed-v2")
accepts_text = info.modality == "text"
```

**After: `11.0.0`**

```python
info = pc.inference.get_model(model="llama-text-embed-v2")
accepts_text = "text" in (info.modalities or [])
```

(v11-index-failed)=
### A failed index ends the readiness wait

`pc.indexes.create()` and every other call that waits for an index to be ready
raise `IndexTerminatedError` when the index reports state `Failed`, as they
already did for `Terminating` and `Disabled`. `10.x` kept polling a failed index
until the timeout ran out and then raised `PineconeTimeoutError`; with no timeout it
never returned. A state this SDK
doesn't know still keeps the wait going.

(v11-namespace-count)=
### A namespace listing may not report a count

`ListNamespacesResponse.total_count` is `None` when the server doesn't report a
count, on REST and gRPC. `10.x` read a missing count as `0`, which looked like an
empty index.

**Before: `10.x`**

```python
page = index.list_namespaces_paginated()
print(f"{page.total_count} namespaces")  # 11.0.0: "None namespaces"; 10.x: "0 namespaces"
```

**After: `11.0.0`**

```python
page = index.namespaces.list_paginated()
if page.total_count is not None:
    count = page.total_count
else:
    count = sum(len(p.namespaces) for p in index.namespaces.list())
```

Nothing raises, unless your code does arithmetic with the count.

(v11-client-side-checks)=
### More requests are checked before they're sent

These calls now raise before calling the API. Some sent the request in `10.x`;
the rest already failed before sending, with a different class or a less useful
message.

**Values that aren't JSON in document updates and filters.** `documents.update`,
and the `filter=` of `documents.search`, `fetch`, and `delete`, refuse a `Decimal`,
`bytes`, `bytearray`, `memoryview`, or `timedelta` value with `PineconeTypeError`,
as `documents.upsert` already did. Convert the value first.

`10.x` sent such a value as a string, so an update stored `9.75` as the string
`"9.75"`, and a filter compared against a string.

`datetime`, `date`, `time`, and `UUID` values are still sent as strings, written
the way `documents.upsert` writes them. For a UTC `datetime` that is
`"2024-01-01T00:00:00+00:00"`, where `10.x` sent `"2024-01-01T00:00:00Z"`. So an
`$eq` filter on a `datetime` no longer matches a string a `10.x` update stored.

A `set` or `frozenset` among the values `documents.update` writes (in `documents`
or `set_fields`) also raises `PineconeTypeError`. `10.x` stored it as a list in no
fixed order, so pass a `list` instead. A set in a filter, such as
`{"$in": {"a", "b"}}`, is still sent as a list.

```python
from decimal import Decimal

index.documents.update(
    namespace="products", documents=[{"_id": "sku-1", "price": Decimal("9.75")}]
)
# PineconeTypeError: at documents[0].price: Request body cannot be JSON-encoded: value of type Decimal is not JSON-serializable.
index.documents.update(
    namespace="products", documents=[{"_id": "sku-1", "price": float(Decimal("9.75"))}]
)
```

**Values JSON can't encode in document updates and filters.** The same calls
refuse a value of any other type JSON has no spelling for, such as an `object()`
or a `complex`, with `PineconeTypeError` naming the field, as `documents.upsert`
does. A dict that contains itself raises `PineconeValueError`, also as `upsert`
does.

`10.x` raised a bare `TypeError` naming neither the field nor the value, or a
`RecursionError`. Both are still raised before anything is sent.

**Retry settings.** `RetryConfig` checks its fields when you build it:

- A `max_retries` that isn't an integer (a `bool` included), or a
  `backoff_factor`, `max_wait` or status code of the wrong type, raises
  `PineconeTypeError`.
- A negative `max_retries`, a negative, NaN or infinite `backoff_factor` or
  `max_wait`, or a status code outside 100-599 raises `PineconeValueError`.

`10.x` accepted them and later failed the first request with a bare
`RuntimeError`, `TypeError` or `ValueError`, or used them silently.

**Passing a single document.** `documents.upsert`, `documents.batch_upsert` and
`documents.update` raise `PineconeTypeError` when given a lone document, a dict,
a string or bytes as `documents=`. Wrap a single document as
`documents=[document]`.

**Per-call `timeout=` on REST.** A REST call now checks its `timeout=` before
sending anything:

- A string or another value that isn't a real number raises `PineconeTypeError`.
- Zero, `False`, a negative number, or NaN raises `PineconeValueError`.
- An infinite timeout means no deadline, as an infinite client `timeout` does. In
  `10.x` a sync call given one raised `OverflowError`.
- Pass `None` to use the client's `timeout`.
- Any other real number, such as a `Fraction`, is sent as a `float`. The sync
  client in `10.x` raised a plain `TypeError` for it.

Outside `index.documents`, which already refused a zero, negative, or NaN number
with `PineconeValueError`, `10.x` passed the values that now raise to the HTTP
library. That raised a plain `TypeError` or `ValueError`, or, for zero or a
negative number, `PineconeConnectionError` or `PineconeTimeoutError`. Those look
retryable but can never succeed.

Everything else that worked in `10.x` still works: an `httpx.Timeout`, a
`(connect, read, write, pool)` tuple, `True` (one second), and an `int` or
`float`.

Batched upserts used to raise nothing for a bad per-call `timeout=`.
`Index.upsert` and `AsyncIndex.upsert` with `batch_size`, `upsert_from_dataframe`,
and `documents.batch_upsert` returned a result in which every batch failed: an
`UpsertResponse` with `has_errors=True`, or a `BatchResult` with every batch
failed. They now raise `PineconeTypeError` or `PineconeValueError` before sending
anything, so code that checks `has_errors` for this case needs to catch the
exception instead.

Streaming assistant `chat` and `chat_completions` (`stream=True`) also check their
per-call `timeout=` with this rule before sending anything.

`GrpcIndex`'s gRPC methods check their per-call `timeout=` differently. A negative
number, NaN, or infinity raises `PineconeValueError`. Zero is accepted, so the call
fails with `PineconeTimeoutError`. A string or a tuple raises a plain `TypeError`.
Its REST-backed methods (`upsert_records`, `search`, `search_records`) follow the
REST rule above.

```python
index.documents.fetch(namespace="products", ids=["sku-1"], timeout="5")
# PineconeTypeError: timeout must be a number of seconds, got str
index.documents.fetch(namespace="products", ids=["sku-1"], timeout=5.0)
```

**NaN and infinity.** A NaN or infinite float in a REST request body raises
`PineconeValueError` naming the field, except in the bodies of `indexes.create`,
`indexes.configure`, and `create_index_from_backup`, which aren't checked. `10.x`
sent it as `null`, so the value was not stored.

```python
index.documents.upsert(
    namespace="products",
    documents=[{"_id": "sku-2", "embedding": embedding, "rating": float("nan")}],
)
# PineconeValueError: at documents[0].rating: Request body cannot be JSON-encoded: float nan is not finite
index.documents.upsert(
    namespace="products", documents=[{"_id": "sku-2", "embedding": embedding, "rating": None}]
)
```

**Deeply nested bodies.** A body nested more than 254 levels deep, such as a
filter built from many nested `$and` clauses, raises `PineconeValueError` where
`10.x` raised `PineconeTypeError`. Catch `PineconeValueError`, or `PineconeError`,
which covers both, where you caught `PineconeTypeError`.

**`score_by` clause arguments.** A clause class given an invalid argument, such as
`TextQuery(query="roman")` with no field, raises `PineconeValueError` where `10.x`
raised a plain `ValueError`. `PineconeValueError` is a `ValueError`, so
`except ValueError` still catches it, and now `except PineconeError` does too.

```python
from pinecone import PineconeError, TextQuery

try:
    TextQuery(query="roman")
except PineconeError as e:  # 10.x: the ValueError escaped this handler
    print(e)
```

**Wrong-typed index tags.** `indexes.create`, `create_for_model`, and `configure`,
sync and async, raise `PineconeTypeError` naming tags when `tags` isn't a mapping
or a key or value isn't a `str`. `10.x` raised a bare `AttributeError` or
`TypeError` from inside the check, which `except PineconeError` missed.

`PineconeTypeError` is a `TypeError`, so `except TypeError` still catches it.

```python
pc.indexes.configure("product-search", tags=["prod"])
# PineconeTypeError: tags must be a mapping of str to str, got list
```

**A `semantic_text` field under another name in `configure`.** When you pass
`schema=`, `configure`, sync and async, now describes the index first, one extra
request. If a `semantic_text` entry is keyed by a name that isn't one of the
index's `semantic_text` fields, it raises `PineconeValueError` and sends nothing.

`10.x` sent it, and the server renamed the field, and its field map, to that key.
So records written with the old field name stopped being embedded.

```python
pc.indexes.configure(
    "docs",
    schema={"fields": {"text": {"type": "semantic_text", "model": "llama-text-embed-v2"}}},
)
# PineconeValueError: schema field 'text' isn't a semantic_text field of index 'docs'; its semantic_text field is 'body'.
```

(v11-dataframe-batch-size)=
### `upsert_from_dataframe` sends 100 rows per request

The default `batch_size` of `upsert_from_dataframe` is 100, down from 500, on
`Index`, `AsyncIndex`, and `GrpcIndex`. A call that leaves `batch_size` out sends
five times as many requests; pass `batch_size=500` to keep the old count where
your rows are small. Nothing warns, and the rows upserted are the same.

(v11-dict-score-by)=
### A dict `score_by` clause is sent as written

`documents.search` sends a dict `score_by` clause, and a dict `fusion`, exactly as
given, and the server checks them. `10.x` checked a dict clause's keys before sending
and raised `PineconeValueError`, so a handler for `PineconeValueError` around
`documents.search` no longer catches these cases:

- An unknown key such as `boost` comes back as a server `INVALID_ARGUMENT` error,
  raised as `ApiError`, with a message that names the key.
- A key that belongs to another clause type, such as `values` on a `text` clause, is
  ignored by the API rather than rejected.
- The older spellings, `field` on a `text` clause and a one-element `fields` on a
  `dense_vector`, `sparse_vector`, `embed` or `sparse_embed` clause, are sent as
  written and accepted, with no `DeprecationWarning`.

**Before: `10.x`**

```python
from pinecone import PineconeValueError

try:
    index.documents.search(
        namespace="products",
        top_k=5,
        score_by=[{"type": "text", "fields": ["title"], "query": "trail", "boost": 2}],
    )
except PineconeValueError as e:
    print(e)
# ApiError: [400 INVALID_ARGUMENT] score_by[0]: 'boost' is not a key of a 'score_by' clause.
```

**After: `11.0.0`**

```python
from pinecone import ApiError

try:
    index.documents.search(
        namespace="products",
        top_k=5,
        score_by=[{"type": "text", "fields": ["title"], "query": "trail", "boost": 2}],
    )
except ApiError as e:
    print(e.code)  # INVALID_ARGUMENT
```

A `dense_vector`, `sparse_vector`, `embed` or `sparse_embed` clause combined with
another clause without `fusion=` raises `PineconeValueError` before sending when the
clause is a typed object. A dict clause is sent as written, and the server rejects it with
an `ApiError` (`INVALID_ARGUMENT`).

(v11-create-for-model-embed)=
### `create_for_model` sends every `embed` key

`create_for_model` sends an `embed` dict as you wrote it:

- It leaves out `metric`, `dimension`, `read_parameters`, and `write_parameters`
  when they are `None`.
- It sends any other key, even when its value is `None`.

An `EmbedConfig` still sends only its own fields.

`10.x` dropped keys it didn't list, such as `processing_location`, and falsy
values, such as `"dimension": 0`, so the index was created with the model's
defaults. `11.0.0` sends those values, and a value Pinecone doesn't accept raises
an error.

**Before: `10.x`**

```python
pc.indexes.create_for_model(
    name="manuals",
    cloud="aws",
    region="us-east-1",
    embed={"model": "llama-text-embed-v2", "field_map": {"text": "body"}, "dimension": 0},
)
# ApiError: [400 INVALID_ARGUMENT]
```

`10.x` created that index at the model's default 1024 dimensions. Remove a key, or
set it to a value the model supports, to get the default.

**After: `11.0.0`**

```python
pc.indexes.create_for_model(
    name="manuals",
    cloud="aws",
    region="us-east-1",
    embed={"model": "llama-text-embed-v2", "field_map": {"text": "body"}},
)
```

(v11-grpc-none-metadata)=
### `None` in gRPC metadata is rejected

Over gRPC, `10.x` dropped a metadata key whose value is `None` from `upsert` and from
`update(set_metadata=...)` and reported success. `11.0.0` sends the `None` you
wrote. The request then fails with the 400 `ApiError` REST already raised, whose
message begins "Metadata value must be a string, number, boolean or list of
strings, got 'null'".

Leave the key out instead of setting it to `None`. Arguments you leave unset, such as
`metadata` or `set_metadata`, are not sent on either transport.

(v11-closed-clients)=
### A closed client stays closed

After `close()`, or after its `with` block ends, a client raises `PineconeError` on
every call it would send over the connections it had open. This covers `Pinecone`,
`AsyncPinecone`, and every index handle, REST and gRPC.

Two things get new connections after `close()`: `pc.inference` or `pc.assistants`
used for the first time, and an index opened from a closed client. Create a new
client instead.

In `10.x` some calls on a closed client still went out, including every gRPC
call, and others raised `RuntimeError`. The error is `PineconeError` itself, not
`PineconeRuntimeError`, so it isn't a `RuntimeError` and `except RuntimeError` no
longer catches it.

**Before: `10.x`**

```python
closed = pc.index("product-search")
closed.close()
try:
    closed.list_namespaces_paginated()
except RuntimeError:  # doesn't catch the 11.0.0 error
    print("this index is closed")
# PineconeError: This client has been closed, so it cannot send requests.
```

**After: `11.0.0`**

```python
from pinecone import PineconeError

try:
    closed.list_namespaces_paginated()
except PineconeError:
    print("this index is closed")

with pc.index("product-search") as scoped:
    scoped.documents.fetch(namespace="products", ids=["sku-1"])
```

Create a new client instead of reusing one after `close()`. An `AsyncPinecone`
used across several `asyncio.run()` calls now works on each, where `10.x` could
raise `RuntimeError: Event loop is closed` on the first call of a later
`asyncio.run()`. Using it from two event
loops at once raises `PineconeError`.

(v11-infinite-timeout)=
### An infinite client timeout means no deadline

`Pinecone(timeout=float("inf"))` now means no deadline on every REST call, sync
and async, including streaming chat. In `10.x` every sync REST call on such a
client raised `OverflowError`. A gRPC index can't run without a deadline, so
`pc.index(..., grpc=True)` on that client raises `PineconeValueError`.

(v11-assistant-operation-wait)=
### Assistant file operations wait for `Completed`

The assistant `upload_file()` and `delete_file()` calls wait for their file operation
and now return only when it reports `Completed`. They raise `PineconeError` when it
reports `Failed`, as `10.x` did.

`10.x` returned as soon as the status was anything other than `Processing` or
`Failed`, so a status it didn't know ended the wait before the operation
finished. The `timeout=` argument still bounds the wait and
raises `PineconeTimeoutError` when it runs out.

(v11-grpc-settings)=
### A gRPC index takes the client's settings

`pc.index(..., grpc=True)` now takes `additional_headers`, `proxy_headers`,
`ssl_ca_certs`, `ssl_verify`, `connection_pool_maxsize`, and `timeout` from the
`Pinecone` client, as `pc.index(...)` does. `10.x` ignored them and used the gRPC
defaults. Where each setting goes:

- `additional_headers` go out as gRPC metadata.
- `ssl_ca_certs` replaces the system roots, as it does on REST.
- `ssl_verify=False` and `connection_pool_maxsize` reach only the REST-backed
  methods (`search`, `search_records`, `upsert_records`, and the import methods),
  because the gRPC channel always verifies certificates and uses one connection.
- `proxy_url` already reached the gRPC channel in `10.x`, and now also reaches the
  REST-backed methods.

`pc.index(..., grpc=True)` raises `PineconeValueError` when a header name in
`additional_headers` can't be sent as gRPC metadata, or when `ssl_ca_certs` holds
no certificate.

The timeout is the change most likely to show. A `timeout` you set on `Pinecone`
now applies to each gRPC call.

`10.x` gave every gRPC call 20 seconds, so a short control-plane timeout can now
cut off a large gRPC upsert or query with `PineconeTimeoutError`. A per-call
`timeout=` can't lengthen it: the channel keeps the client's deadline, and the
shorter of the two applies. Leave `timeout` unset on the client you take a gRPC
index from, and the index keeps 20 seconds.

**Before: `10.x`**

```python
pc_short = Pinecone(api_key="your-api-key", timeout=5)
grpc_index = pc_short.index("article-search", grpc=True)
grpc_index.query(vector=[0.012, -0.087, 0.153], top_k=10)  # 1536-dim vector
```

`10.x` gave that query 20 seconds; `11.0.0` gives it 5.

**After: `11.0.0`**

```python
pc_data = Pinecone(api_key="your-api-key")  # no timeout: gRPC calls keep 20 seconds
grpc_index = pc_data.index("article-search", grpc=True)
grpc_index.query(vector=[0.012, -0.087, 0.153], top_k=10)  # 1536-dim vector
```

Or set `Pinecone(timeout=...)` at least as long as your slowest gRPC call needs.

A `RetryConfig` passed to `Pinecone`, or straight to `GrpcIndex(retry_config=...)`,
also reaches a gRPC index's REST-backed methods now. Its `max_retries` and
`retryable_status_codes` change how often `search`, `search_records`,
`upsert_records`, and the import methods retry.

Those methods retry connection errors and timeouts too (`start_import` only when
the connection never opened), so `max_retries` multiplies their per-call timeout.
See [`start_import` isn't
retried](#v11-start-import-retry).

(v11-http-host)=
### A configured gRPC scheme applies to the whole gRPC index

A `grpc_scheme` you set, by argument or by `PINECONE_GRPC_SCHEME`, now also applies
to the REST-backed methods of a gRPC index, and `index.host` reports it. `10.x`
dialled those methods over `https://`, so with `grpc_scheme="http"` against
Pinecone Local or a plaintext proxy, `search`, `search_records`,
`upsert_records`, and the import methods failed with a TLS error
(`PineconeConnectionError`).

```python
local = Pinecone(api_key="your-api-key", grpc_scheme="http").index(
    host="localhost:5081", grpc=True
)
print(local.host)  # http://localhost:5081 (10.x: https://localhost:5081)
```

With no scheme configured, nothing changes. Always give the port with an `http`
host: without one, both the gRPC and the REST calls dial port 443. A plaintext `http://` connection sends
your API key without TLS, so use it only for Pinecone Local or a local proxy.

A host written with an uppercase scheme now keeps that scheme, in lowercase, on
REST and gRPC indexes. `10.x` didn't recognize it and prepended `https://`, so
`HTTP://localhost:5081` became `https://HTTP://localhost:5081` and every request
failed.

```python
print(pc.index(host="HTTP://localhost:5081").host)  # http://localhost:5081
```

(v11-projects-exists)=
### `admin.projects.exists()` raises instead of guessing

`10.x` returned `True` when the lookup failed for any reason other than a 404, so a
403, a server error or a connection failure read as "the project exists". `11.0.0`
raises that error: `ForbiddenError`, `ServiceError`, `PineconeConnectionError`,
or whichever class the failure maps to. `True` and `False` now both mean what they say. An empty or
whitespace-only `project_id` or `name`, which `10.x` also answered with `True`, now
raises `PineconeValueError`.

(v11-delete-with-cleanup)=
### `admin.projects.delete_with_cleanup()` deletes what lists leave out

`delete_with_cleanup()` now also deletes the indexes, collections, and backups
that `2026-10` leaves out of list results, so it can empty and delete a project
that holds them. `10.x` deleted only what the list calls returned. When one of
those indexes has deletion protection on, which this API version can't turn off,
the call raises `ForbiddenError` at once, without retrying, and the message says
how to turn it off. The project and anything not yet deleted are
left in place, so turn deletion protection off and call it again.

(v11-last-page-token)=
### The last page of a list has a `None` token

A listing can end with an empty `next` token, `""`, instead of leaving the token
out. `11.0.0` reads `""` as `None`.

`10.x` read it as another page, so every listing that met one requested the same
page forever. These listings now stop:

- `index.list()`, `list_imports()`, `list_namespaces()`, and `documents.list()`
- the assistant, file, and operation listings
- the backup schedule listings
- the admin listings of users, service accounts, invites, and role bindings

On the last page, `pagination.next` of a `*_paginated` call or a backup listing,
and `next` of an assistant `*_page` call, are `None`.

A loop that pages by hand should stop on `pagination.next`, not on `pagination`:
the last page can carry a `pagination` object whose `next` is `None`.

```python
namespace_names: list[str] = []
token = None
while True:
    page = index.namespaces.list_paginated(pagination_token=token)
    namespace_names += [namespace.name for namespace in page.namespaces]
    token = page.pagination.next if page.pagination else None
    if token is None:
        break
```

Nothing warns. A loop that hung on such a listing in `10.x` now finishes.

(v11-paginator-limit)=
### A list with `limit` stops at the limit

When `limit` runs out exactly at the end of a page, a list paginator stops there.
`10.x` fetched one more page first, so its `pagination_token` pointed past a page
that was never read, and resuming from it skipped that page.

`11.0.0` makes one fewer request, and resuming from `pagination_token` continues
from the next unread item. Nothing warns. Only code that saves `pagination_token` and resumes from it
sees a difference.

(v11-error-text)=
### Error text changes

Message text that changed, for code that matches on it. Branch on the exception
class, `status_code`, and the server's error code instead.

- A dict `score_by` clause with an unknown key names the clause and the
  keys it accepts. For an `embed` clause with a `params` key, `11.0.0` says
  ``'score_by[0]' (type 'embed'): Object contains unknown field `params`. Clauses of
  type 'embed' accept the keys: type, query, field, fields, parameters.`` where
  `10.x` said only ``Object contains unknown field `params` ``.
- A body nested too deep says `Request body cannot be JSON-encoded: it nests dicts
  and lists more than 254 levels deep.` `10.x` said `Request body cannot be
  JSON-encoded: Recursion limit reached`.
- `repr` of a `Document` reads `Document(id='c0', score=0.8675, fields=['claim'])`.
  `10.x` printed `Document(_id='c0', score=0.8675, ...)`. Reading a missing field
  raises `'Document' has no field 'year'` where `10.x` said `'Document' has no
  attribute 'year'`.
- The `AttributeError` for the removed top-level `pinecone.configure_index` and
  `pinecone.scale_index` says to call `indexes.configure`, with
  `pc.indexes.configure('my_index', deployment={'replicas': 2})` as its example.
  `10.x` said to call `configure_index` and showed
  `pc.configure_index('my_index', replicas=2)`.
- `pc.index(name=...)` on an index `2026-10` can't describe still raises
  `FailedPreconditionError` with reason `RESOURCE_INCOMPATIBLE_WITH_API_VERSION`,
  and its message now adds that `pc.index(host=...)` still opens the index, with
  the host from the Pinecone console. See [Incompatible
  resources](incompatible-resources.md).
- `str(exc)` of a data-plane REST error names the error code: `11.0.0` prints
  `[400 INVALID_ARGUMENT] message` where `10.x` printed `[400] message`. Control-plane
  errors already read like `[404 NOT_FOUND] message` in `10.x`. See
  [data-plane REST errors](v11-error-fields.md#data-plane-rest-errors-set-code-reason-and-details).
- `str(exc)` of an `ApiError` adds the server's reason and details when it sends
  them: `[400 INVALID_ARGUMENT] message (reason: TOO_MANY_DOCUMENTS, details: {...})`.
  `repr(exc)` shows `code=` where `10.x` showed `error_code=`, and adds `reason=` and
  `details=` when they are set.
- `update(filter={})` raises `filter must contain at least one condition, got {}.
  The metadata filter matches every record, so the update was rejected.` `10.x`
  ended it with `Update with empty metadata filter is not allowed`.

(v11-unknown-values)=
### Values this SDK version doesn't know read as `None`

Pinecone adds enum values and modes without a new API version,
so response models read a value they don't know as `None` instead of failing.

A read capacity `mode` this SDK doesn't know reads as `read_capacity=None`, so
describing or listing such an index works. `10.x` raised `ResponseParsingError`
on describe, and `pc.indexes.list()` logged a message and left the index out.

The same holds for a read capacity `status` without a `state`:
`read_capacity.status.state` reads as `None`.
`archive-search` below is an index whose read capacity mode this SDK doesn't know.

**Before: `10.x`**

```python
from pinecone import ResponseParsingError

try:
    mode = pc.indexes.describe("archive-search").read_capacity.mode
except ResponseParsingError:
    mode = "unknown"
# AttributeError: 'NoneType' object has no attribute 'mode'
```

**After: `11.0.0`**

```python
rc = pc.indexes.describe("archive-search").read_capacity
mode = rc.mode if rc is not None else "unknown"
names = [i.name for i in pc.indexes.list()]  # includes archive-search; 10.x left it out
```

The same rule covers every response, where `10.x` raised `ResponseParsingError`
for the whole response:

- A schema field of a type this SDK doesn't know is left out of
  `index.schema.fields`. `10.x` raised `ResponseParsingError` on describe and left
  the index out of `pc.indexes.list()`.
- A `deployment_type` this SDK doesn't know reads as `deployment=None`, and the
  deprecated `spec` as an empty `IndexSpec`. `IndexModel.deployment` is now typed
  `IndexDeployment | None`.
- An API key role this SDK doesn't know stays the `str` the API sent, so
  `APIKeyModel.roles` is typed `list[APIKeyRole | str]`, `APIKeyModel.role` is typed
  `APIKeyRole | str`, and `.value` fails on that entry. `10.x` failed to read the
  key, and any key list holding it.
- A model parameter whose `allowed_values` or `default` is a list or an object
  reads as given, and both fields are typed `Any`. `10.x` raised
  `ResponseParsingError` from `list_models()` and `get_model()` for such a model.
- An embedding of a `vector_type` this SDK doesn't know comes back from
  `pc.inference.embed` as an `UnknownEmbedding`, importable from `pinecone`,
  holding `vector_type` and the raw item.
- Anywhere else, an unknown value reads as `None` where the field allows it, and
  an unknown item in a list, such as an Assistant content block, is left out.

```python
from pinecone import Admin, APIKeyRole

admin = Admin(client_id="your-client-id", client_secret="your-client-secret")
key = admin.api_keys.describe(api_key_id="key-abc123")
roles = [role.value if isinstance(role, APIKeyRole) else role for role in key.roles]
print(roles)  # ['ProjectEditor', 'IndexAuditor']
```

The `Embedding` type alias (`from pinecone.models import Embedding`) now includes
`UnknownEmbedding`, because `embed()` can
return one. Code annotated with `Embedding` that handles `SparseEmbedding` and treats
everything else as dense stops type-checking, because "not sparse" no longer means
`DenseEmbedding`. Handle `UnknownEmbedding` before reading `.values`.

(v11-server-errors)=
### A read capacity change during another raises `ConflictError`

A read capacity change made while another is still being applied, including the
provisioning right after create, fails with error code `ABORTED`. Under `2026-07`
the same case was refused as forbidden, so it now raises `ConflictError` where
`10.x` raised `ForbiddenError`. `configure` doesn't retry this `ConflictError`.

`create` stops waiting once the index is ready, which can come before its dedicated
read capacity is: `read_capacity.status.state` is still `"Migrating"` or
`"Scaling"` until it is. The snippets switch `support-tickets` from autoscaling to
two fixed replicas.

**Before: `10.x`**

```python
from pinecone import ForbiddenError

two_replicas = {
    "mode": "Dedicated",
    "dedicated": {"scaling": "Manual", "manual": {"replicas": 2}},
}
try:
    pc.indexes.configure("support-tickets", read_capacity=two_replicas)
except ForbiddenError:
    print("a change is still being applied")
# ConflictError: [409 ABORTED]
```

**After: `11.0.0`**

```python
import time

from pinecone import ConflictError

two_replicas = {
    "mode": "Dedicated",
    "dedicated": {"scaling": "Manual", "manual": {"replicas": 2}},
}
for attempt in range(5):
    try:
        pc.indexes.configure("support-tickets", read_capacity=two_replicas)
        break
    except ConflictError as e:
        if e.code != "ABORTED" or attempt == 4:
            raise
        time.sleep(2**attempt)
```

`ForbiddenError` on a read capacity request still has other causes, such as an
organization without replica autoscaling, so don't retry it.

(v11-error-reason)=
### `ApiError.reason` is the server's reason

Over REST, `10.x` set `reason` to the HTTP reason phrase, such as `"Not Found"`;
over gRPC it was always `None`. `11.0.0` sets it to the server's `error.reason`,
such as `"TOO_MANY_DOCUMENTS"`, and to `None` when the server names no reason, as
most errors don't. Nothing raises: code that logs or compares `e.reason` gets a
different value.

**Before: `10.x`**

```python
from pinecone import NotFoundError

try:
    pc.indexes.describe("retired-index")
except NotFoundError as e:
    phrase = e.reason  # 10.x: "Not Found"; 11.0.0: None
```

**After: `11.0.0`**

```python
import http

try:
    pc.indexes.describe("retired-index")
except NotFoundError as e:
    try:
        phrase = http.HTTPStatus(e.status_code).phrase  # "Not Found"
    except ValueError:
        phrase = ""  # a status Python doesn't name, such as 499
    server_reason = e.reason  # None, or the server's reason, such as "TOO_MANY_DOCUMENTS"
```

[API errors carry code, reason and details](v11-error-fields.md) covers `details`,
`typed_details`, and `ErrorReason`.

(v11-monthly-limit)=
### A spent monthly quota isn't retried

A 429 whose reason is `MONTHLY_LIMIT_EXCEEDED` raises `RateLimitError` on the
first response that names that reason, over REST and gRPC, and a bulk batch that failed with it has
`BatchError.retryable` set to `False`. `10.x` retried it like any other 429 and
marked the batch retryable, though no retry succeeds until the quota resets. Other
429s are retried as before.

(v11-start-import-retry)=
### `start_import` isn't retried once the request may have arrived

The server starts a new import for every `start_import` request it accepts, so a
retry after a lost response could start the same import twice. `start_import`, on
`Index`, `AsyncIndex`, and `GrpcIndex`, now retries only when the request can't
have reached the server: a connection that failed to open, a wait for a pooled
connection that timed out, or a 429 or 503 response. `10.x` retried it like any
other call, on every transport error and on 408, 500, 502, and 504; those now raise
on the first attempt.

Before you call `start_import` again after it raises, check `list_imports()` for
the import the failed call may have started.

(v11-grpc-error-classes)=
### gRPC errors raise the same classes as REST

Over gRPC, `10.x` raised a bare `PineconeError`, with no status code or error code,
for `FAILED_PRECONDITION`, `ABORTED`, `OUT_OF_RANGE`, `UNIMPLEMENTED`, `DATA_LOSS`,
and `CANCELLED`, and a plain `ApiError` for `RESOURCE_EXHAUSTED`. `11.0.0` raises the
class REST raises for the same error, with `code` set to the status name;
[the table](v11-error-fields.md) lists each one.

A `CANCELLED` from the client's own timeout still raises `PineconeTimeoutError`.
`UNAVAILABLE` and `DEADLINE_EXCEEDED` still raise `PineconeConnectionError` and
`PineconeTimeoutError` over gRPC, where REST raises `ServiceError` (503, 504).

Over REST, a data-plane
`FAILED_PRECONDITION` from an endpoint other than the documents API arrives with
`status_code` 400. It raises `FailedPreconditionError` where `10.x` raised a plain
`ApiError`. The documents API (`index.documents`) sends it with `status_code` 412, which
already raised `FailedPreconditionError` in `10.x`.

Every one of these classes is an `ApiError`, so `except PineconeError` and
`except ApiError` still catch them. A handler that catches `ApiError` before
`PineconeError`, and counts on these statuses skipping it, now takes the other
branch.

The gRPC channel retries `ABORTED` and `RESOURCE_EXHAUSTED` first, as in `10.x`,
so these classes reach your code only once its retries run out. This uses
the gRPC index from [A gRPC index takes the client's
settings](#v11-grpc-settings), with a write that conflicts with another.

**Before: `10.x`**

```python
from pinecone import ApiError, PineconeError

try:
    grpc_index.upsert(vectors=[("vec-1", [0.012, -0.087, 0.153])], namespace="articles")  # 1536-dim vector
except ApiError as e:
    outcome = f"rejected with HTTP {e.status_code}"  # 11.0.0: ABORTED lands here
except PineconeError:
    outcome = "gRPC error"  # 10.x: ABORTED landed here
```

**After: `11.0.0`**

```python
from pinecone import ConflictError

try:
    grpc_index.upsert(vectors=[("vec-1", [0.012, -0.087, 0.153])], namespace="articles")  # 1536-dim vector
except ConflictError as e:
    outcome = f"{e.code}: retry the write"
```

In bulk results, `BatchError.retryable` is now `False` for gRPC
`FAILED_PRECONDITION`, `OUT_OF_RANGE`, and `UNIMPLEMENTED`, which `10.x` marked
retryable, because resending the same batch doesn't fix them. Over REST, a
data-plane `ABORTED` (409) or `CANCELLED` (499) batch is now retryable, as it is
over gRPC.

(v11-grpc-status-on-2xx)=
### A gRPC error status on a 2xx response raises

Over REST, a 2xx response that carries a non-zero `grpc-status` header now raises.
`10.x` returned normally, so a call that ignores the response body, such as `delete`,
reported nothing. `11.0.0` raises the class REST raises for the matching HTTP
status, such as `ServiceError` with `status_code` 501 and `code` `"UNIMPLEMENTED"`.

(v11-pinecone-error-classes)=
### Argument and state errors raise Pinecone classes

Some calls that `10.x` rejected with a built-in `ValueError`, `TypeError`, or
`RuntimeError`, such as an unexpected keyword argument or `upsert_from_dataframe`
without `pandas` installed, now raise `PineconeValueError`,
`PineconeTypeError`, or the new `PineconeRuntimeError`. Each one also inherits from
the built-in it replaces, so `except ValueError`, `except TypeError`, and
`except RuntimeError` still catch it, and `except PineconeError` now catches it
too. A traceback names the new class, such as
`PineconeTypeError: Index() got unexpected keyword arguments: ['retry_config']`.

Code needs a change only if it checks the exact class, such as
`type(e) is ValueError`, or catches `PineconeError` before a built-in and expects
these errors to skip that handler.

**Before: `10.x`**

```python
from pinecone import Index, PineconeError, RetryConfig

host = "article-search-abc1234.svc.us-east1-gcp.pinecone.io"
try:
    Index(host=host, api_key="your-api-key", retry_config=RetryConfig(max_retries=5))
except PineconeError:
    verdict = "request failed"  # 11.0.0: lands here
except TypeError:
    verdict = "bad argument"  # 10.x: landed here
```

**After: `11.0.0`**

```python
from pinecone import PineconeTypeError

try:
    Index(host=host, api_key="your-api-key", retry_config=RetryConfig(max_retries=5))
except PineconeTypeError:
    verdict = "bad argument"
```

(v11-docs-corrections)=
## Docs corrections

(v11-org-values)=
### Organization values are lowercase

The server reports an organization's `plan`, `payment_status`, and `support_tier`
in lowercase. The `10.x` docs showed them capitalized, so code
that compares with a value such as `"Standard"` was never `True`. No `11.0.0`
behavior changed here: the SDK passes the values through as the server sends them.

```python
from pinecone import Admin

admin = Admin(client_id="your-client-id", client_secret="your-client-secret")
org = admin.organizations.describe(organization_id="org-abc123")
on_standard = org.plan == "standard"
past_due = org.payment_status == "past_due"
```

Handle a value you don't list, such as a new plan name, instead of assuming one of
yours matches.

(v11-update-dry-run)=
### `dry_run` applies only to an update by filter

`index.update(dry_run=True)` applies only to an update by `filter`, where it returns
the match count without writing. The `10.x` docs said an update by `id` ignored
`dry_run`; don't set it there.

(v11-deprecated)=
## Deprecated in V11

Everything here still works in `11.0.0`. A later major version removes it.

(v11-namespaces-resource)=
### Namespace methods moved to `index.namespaces`

`Index`, `AsyncIndex`, and `GrpcIndex` group their namespace methods under a
`namespaces` resource. The flat methods still work, take the same arguments, and
return the same results, with no warning.

**Before: `10.x`**

```python
index.create_namespace(name="movies-en")
ns = index.describe_namespace(name="movies-en")
page = index.list_namespaces_paginated(limit=10)
for page in index.list_namespaces(prefix="movies-"):
    print([ns.name for ns in page.namespaces])
index.delete_namespace(name="movies-en")
```

**After: `11.0.0`**

```python
index.namespaces.create(name="movies-en")
ns = index.namespaces.describe(name="movies-en")
page = index.namespaces.list_paginated(limit=10)
for page in index.namespaces.list(prefix="movies-"):
    print([ns.name for ns in page.namespaces])
index.namespaces.delete(name="movies-en")
```

The flat `describe_namespace` and `delete_namespace` still accept the namespace as
`namespace=`, with no warning. `index.namespaces.describe` and
`index.namespaces.delete` take only `name=`, so pass `name=` when you move a call
over.

(v11-deprecation-table)=
### Deprecation table

| Old | New | Status in `11.0.0` | First version that warned |
|---|---|---|---|
| `read_capacity["dedicated"]["manual"]["shards"]` in a request | `read_capacity["dedicated"]["shards"]` | Works, warns. Sent as `dedicated.shards` unless that is also set | `11.0.0` (`DeprecationWarning`, pointing at your line) |
| `ScalingConfigManual.shards` (`read_capacity.dedicated.manual.shards`) | `ReadCapacityDedicatedConfig.shards` | Works silently. Filled from `dedicated.shards` | None yet |
| `ModelInfo.modality` | `ModelInfo.modalities` | Works silently. `"text"` when `modalities` lists it, else its only entry, else `None` | None yet |
| `ApiError.error_code` | `ApiError.code` | Works silently. Reads and sets `code`; constructors take `code=` or `error_code=` | None yet |
| `index.create_namespace()` | `index.namespaces.create()` | Works silently | None yet |
| `index.describe_namespace()` | `index.namespaces.describe()` | Works silently | None yet |
| `index.delete_namespace()` | `index.namespaces.delete()` | Works silently | None yet |
| `index.list_namespaces()` | `index.namespaces.list()` | Works silently | None yet |
| `index.list_namespaces_paginated()` | `index.namespaces.list_paginated()` | Works silently | None yet |
