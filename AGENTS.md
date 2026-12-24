# Pinecone Python SDK

The Pinecone Python SDK provides access to the Pinecone vector database. Use `Pinecone` for control-plane operations (creating and managing indexes) and `Index` for data-plane operations (documents, vectors, records). The `pc.index("name")` method bridges the two.

## Quick Start

An index declares its fields as a schema. Declaring a schema makes it a document index: read and write it through `index.documents`, and each record is a JSON document whose fields you named yourself.

```python
import os
from pinecone import DenseVectorQuery, Pinecone

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Create an index. This blocks until the index is ready.
pc.indexes.create(
    name="movie-recommendations",
    schema={"fields": {"your_vector": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}},
    deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
)

# Get a handle to the index (data-plane operations)
index = pc.index("movie-recommendations")

# Upsert documents. Each one needs an `_id`; every other key is either a
# field declared in the schema or arbitrary metadata.
index.documents.upsert(
    namespace="movies-en",
    documents=[
        {"_id": "movie-42", "your_vector": [0.012, -0.087, 0.153], "title": "Arrival"},  # 1536-dim vector
        {"_id": "movie-43", "your_vector": [0.045, 0.021, -0.064], "title": "Interstellar"},  # 1536-dim vector
    ],
)

# Search. `score_by` names the field to compare against.
results = index.documents.search(
    namespace="movies-en",
    top_k=5,
    score_by=[DenseVectorQuery(field="your_vector", values=[0.012, -0.087, 0.153])],  # 1536-dim vector
    include_fields=["title"],
)
for doc in results.matches:
    print(doc.id, doc.score, doc.title)  # or doc["title"], doc.get("title")
```

Upserts apply asynchronously, so a document may not be visible to the next search immediately.

Two other data-plane interfaces exist, and the way the index was created decides which one applies: an index created with the deprecated top-level `dimension=`/`metric=` answers on `index.upsert`/`index.query` (see "Store and retrieve vectors" below), and a legacy integrated index, created with `pc.indexes.create_for_model(...)`, requires the legacy Records API: `index.upsert_records`/`index.search` (see "Legacy integrated indexes" below). See the [quickstart](https://sdk.pinecone.io/python/getting-started/quickstart.html) for the full picture.

## Key Classes

| Class | Import | Purpose |
|---|---|---|
| `Pinecone` | `from pinecone import Pinecone` | Sync client for control-plane operations (indexes, collections, backups) |
| `AsyncPinecone` | `from pinecone import AsyncPinecone` | Async variant of `Pinecone` for use with `asyncio` |
| `Index` | Obtained via `pc.index("name")` | Sync client for data-plane operations (documents, upsert, query, delete, fetch) |
| `AsyncIndex` | Obtained via `async_pc.index("name")` | Async variant of `Index` |
| `Admin` | `from pinecone import Admin` | Organization and project management via OAuth2 credentials |

## Control Plane vs Data Plane

`Pinecone` manages indexes, collections, and backups. It talks to the Pinecone control-plane API. `Index` performs data-plane operations (documents, upsert, query, fetch, delete) against a specific index. It talks to the data-plane API hosted on the index's own endpoint. Call `pc.index("name")` to get an `Index` handle from a `Pinecone` client. The two use different hosts and authentication scopes.

## Common Workflows

### Store and retrieve vectors

`index.upsert()`/`index.query()` are for indexes created with the deprecated top-level `dimension=`/`metric=`, not `schema=`. The server rejects them on a schema-based (document) index.

```python
from pinecone import Pinecone, Vector

pc = Pinecone(api_key="your-api-key")
index = pc.index("article-search")

index.upsert(vectors=[
    Vector(id="article-101", values=[0.012, -0.087, 0.153],  # 1536-dim vector
           metadata={"topic": "science", "year": 2024}),
])

results = index.query(
    vector=[0.012, -0.087, 0.153], top_k=10,  # 1536-dim vector
    filter={"topic": "science"}, namespace="articles-en",
)
```

Use `query()` for raw vector search on standard indexes. Use `search()` for text or vector search on legacy integrated indexes (created with `create_for_model`).

### Data loading methods

| Method | Use when | Batching |
|--------|----------|----------|
| `index.documents.upsert(namespace=, documents=[...])` | Your index declares a `schema=` (document index) | Manual — all documents in one request |
| `index.upsert(vectors=[...])` | You have pre-computed vectors (<1000 per call) | Manual — all vectors in one request |
| `index.upsert_from_dataframe(df)` | You have a pandas DataFrame of vectors | Automatic — batches of 100 (configurable) |
| `index.upsert_records(records=[...])` | Your index is a legacy integrated index (created with `create_for_model`) | Manual — all records in one request |
| `index.bulk_imports.start(uri="s3://...")` | Millions of vectors in cloud storage (Parquet) | Server-side — fully async |

For datasets larger than ~1000 vectors, use `upsert_from_dataframe()` or `index.bulk_imports.start()`. Do not pass more than ~1000 vectors to a single `upsert()` call.

### Integrated embedding on a document index

Document indexes support fields with integrated embedding: a `string` field with `embed` (dense) and/or `sparse_embed` (sparse) has Pinecone embed its text on write and the query text on search. Search it with `EmbedQuery` / `SparseEmbedQuery`, which must be the only clause in `score_by` unless the search passes `fusion=`.

```python
from pinecone import EmbedQuery, Pinecone, SchemaBuilder

pc = Pinecone(api_key="your-api-key")
pc.indexes.create(
    name="articles",
    schema=SchemaBuilder().add_string_field("body", embed=True, sparse_embed=True).build(),
)
index = pc.index("articles")
index.documents.upsert(namespace="en", documents=[{"_id": "a1", "body": "Roman aqueducts"}])
results = index.documents.search(
    namespace="en", top_k=5, score_by=[EmbedQuery(field="body", query="how did Rome move water")]
)
```

Text is stored (and full-text searchable) by default. `store_text=False` embeds it without storing it: the field can then be searched only with an embed clause, and naming it in `include_fields` fails with a 400.

Hybrid search (keywords plus meaning) fuses the clauses' rankings with `fusion=`:

```python
from pinecone import EmbedQuery, RrfFusion, TextQuery

results = index.documents.search(
    namespace="en",
    top_k=5,
    score_by=[TextQuery(query="aqueducts", fields=["body"]), EmbedQuery(field="body", query="how did Rome move water")],
    fusion=RrfFusion(),
)
```

### Legacy integrated indexes

`create_for_model` creates a legacy integrated index, and legacy integrated indexes require the legacy Records API (`upsert_records`, `search`). For new indexes, use a document index with integrated embedding (above).

```python
from pinecone import EmbedConfig, Pinecone

pc = Pinecone(api_key="your-api-key")
pc.indexes.create_for_model(
    name="product-catalog",
    cloud="aws",
    region="us-east-1",
    embed=EmbedConfig(model="multilingual-e5-large", field_map={"text": "description"}),
)
index = pc.index("product-catalog")
index.upsert_records(namespace="products", records=[
    {"_id": "prod-001", "description": "Lightweight running shoes", "category": "footwear"},
])
results = index.search(
    namespace="products",
    top_k=5,
    inputs={"text": "comfortable shoes for trail running"},
)
for hit in results.result.hits:
    print(hit.id, hit.score)
```

### Generate embeddings and rerank

```python
pc = Pinecone(api_key="your-api-key")

# Embed text
response = pc.inference.embed(
    model="multilingual-e5-large",
    inputs=["How do I reset my password?"],
    parameters={"input_type": "query"},
)

# Rerank documents by relevance
result = pc.inference.rerank(
    model="pinecone-rerank-v0", query="best budget laptop", top_n=2,
    documents=["Affordable laptops under $500", "Premium gaming desktops"],
)
```

### Other data-plane operations

```python
pc = Pinecone(api_key="your-api-key")
index = pc.index("article-search")

# Fetch vectors by ID and inspect their values and metadata
result = index.fetch(ids=["movie-42", "movie-87"])
print(result.vectors["movie-42"].values)
print(result.vectors["movie-42"].metadata)

# Delete specific vectors or an entire namespace
index.delete(ids=["movie-42"])
index.delete(delete_all=True, namespace="old-data")

# Check vector counts and which namespaces exist
stats = index.describe_index_stats()
print(stats.total_vector_count)
print(stats.namespaces)
```

### Metadata filtering

Filter vectors by metadata fields using the operators below. Filters work on `query(filter=...)`, `search(filter=...)`, and `documents.search(filter=...)`.

| Operator | Description |
|----------|-------------|
| `$eq` / `$ne` | Equal / not equal |
| `$gt` / `$gte` / `$lt` / `$lte` | Numeric comparison |
| `$in` / `$nin` | Set membership / exclusion |
| `$and` / `$or` | Logical combinators |

```python
# Range filter
results = index.query(vector=[...], top_k=10, filter={"year": {"$gte": 2020, "$lte": 2024}})

# Set membership
results = index.query(vector=[...], top_k=10, filter={"category": {"$in": ["science", "tech"]}})

# Combined condition
results = index.query(vector=[...], top_k=10,
    filter={"$and": [{"year": {"$gte": 2020}}, {"category": {"$in": ["science"]}}]})
```

### Backups and collections

```python
pc = Pinecone(api_key="your-api-key")

# Create a backup of an index
backup = pc.backups.create(index_name="my-index", name="pre-migration")

# Restore the backup as a new index
pc.backups.restore(backup_id=backup.backup_id, name="my-index-restored")

# Collections (snapshots for pod-based indexes)
pc.collections.create(name="snapshot", source="my-index")
collection = pc.collections.describe("snapshot")
```

### Organization and project management (Admin API)

The `Admin` client uses OAuth2 credentials (not API keys) for organization-level operations.

```python
from pinecone import Admin, Pinecone

admin = Admin(client_id="my-client-id", client_secret="my-client-secret")
# Or set PINECONE_CLIENT_ID and PINECONE_CLIENT_SECRET env vars

# List organizations and projects
for org in admin.organizations.list():
    print(org.name, org.id)

# Create a project and API key
project = admin.projects.create(name="my-project")
key = admin.api_keys.create(project_id=project.id, name="my-key")

# Bridge to Pinecone for data operations
pc = Pinecone(api_key=key.value)
pc.indexes.create(
    name="my-index",
    schema={"fields": {"your_vector": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}},
    deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
)
```

OAuth credentials are created in the Pinecone console under Organization Settings → Service Accounts.

## Async Usage

```python
from pinecone import AsyncPinecone

async with AsyncPinecone(api_key="your-api-key") as pc:
    desc = await pc.indexes.describe("my-index")
    index = await pc.index(host=desc.host)
    async with index:
        results = await index.query(vector=[0.012, -0.087, 0.153], top_k=5)
        for match in results.matches:
            print(match.id, match.score)
```

```python
# Async with a legacy integrated index (legacy Records API)
async with AsyncPinecone(api_key="your-api-key") as pc:
    desc = await pc.indexes.describe("my-index")
    index = await pc.index(host=desc.host)
    async with index:
        await index.upsert_records(
            namespace="articles",
            records=[
                {"_id": "doc1", "text": "Vector databases enable similarity search."},
                {"_id": "doc2", "text": "RAG combines search with LLMs."},
            ],
        )
        results = await index.search(
            namespace="articles",
            top_k=5,
            inputs={"text": "how does vector search work?"},
        )
        for hit in results.result.hits:
            print(hit.id, hit.score)
```

**Note:** `AsyncPinecone.index()` is a coroutine whether you pass `name=` or `host=` — use `await pc.index(name="my-index")` or `await pc.index(host=desc.host)`. With `name=`, on cache miss it performs a non-blocking `await pc.indexes.describe(name)` to resolve the host automatically, matching sync `Pinecone.index(name=...)` behavior.

## Error Handling

All SDK exceptions inherit from `PineconeError`:

```
PineconeError
├── ApiError              # HTTP error from the API (has .status_code, .body)
│   ├── NotFoundError     # 404
│   ├── UnauthorizedError # 401
│   ├── ForbiddenError    # 403
│   ├── PaymentRequiredError      # 402
│   ├── FailedPreconditionError   # 412
│   ├── PayloadTooLargeError      # 413
│   ├── ConflictError     # 409
│   ├── RateLimitError    # 429
│   └── ServiceError      # 5xx
├── PineconeValueError    # Invalid argument (also a ValueError)
├── PineconeTypeError     # Wrong type (also a TypeError)
├── PineconeRuntimeError  # Invalid state or missing optional dependency (also a RuntimeError)
├── PineconeTimeoutError  # Request timed out
├── PineconeConnectionError # Network connectivity failure
├── IndexInitFailedError  # Index entered InitializationFailed while waiting for readiness
├── IndexTerminatedError  # Index entered Failed/Terminating/Disabled while waiting for readiness
└── ResponseParsingError  # Unexpected response format
```

Catch specific exceptions (`NotFoundError`, `UnauthorizedError`, etc.) or the base `ApiError` for HTTP errors. `ApiError` exposes `.status_code` and `.body` attributes.

```python
from pinecone import Pinecone, ApiError, PineconeError

pc = Pinecone()
index = pc.index("my-index")
try:
    index.upsert(vectors=[("id1", [0.1, 0.2, 0.3])])
except ApiError as e:
    print(e.status_code, e.body)  # HTTP error — check status code
except PineconeError as e:
    print(e)  # Validation, timeout, or connection error
```

**Retry behavior (HTTP):** All HTTP methods (GET, HEAD, POST, PUT, PATCH, DELETE) are automatically retried on transient failures: connection errors (`httpx.TransportError`), 408 Request Timeout, 429 Too Many Requests (except a 429 whose reason is `MONTHLY_LIMIT_EXCEEDED`, raised at once), and 5xx (500, 502, 503, 504). The exception is `index.bulk_imports.start`, which does not automatically retry a request that may already have reached the server. Pinecone's data-plane writes are idempotent at the server (upsert overwrites by ID, delete-by-ID is idempotent, update-by-ID is idempotent), so retrying upsert/query/fetch/delete/update on transient errors is safe. Backoff is decorrelated jitter: `uniform(backoff_factor, min(max_wait, prev_delay * 3))`, seeded with `prev_delay = backoff_factor`. `RetryConfig` passed to `Pinecone`/`AsyncPinecone` configures the control plane, and, when set explicitly, `GrpcIndex` including its REST-backed methods; it does not reach `Index`/`AsyncIndex` data-plane REST calls, which keep fixed defaults (`max_retries=3`, `backoff_factor=0.25`) and accept no `retry_config` at all. See `docs/guides/retries.md`.

**Retry behavior (gRPC):** gRPC retries exactly three codes — UNAVAILABLE, RESOURCE_EXHAUSTED (rate limit; not when its reason is `MONTHLY_LIMIT_EXCEEDED`), and ABORTED (concurrency conflict) — and this set is fixed, not configurable. DEADLINE_EXCEEDED is not retried — set a longer client timeout instead. All three default retryable codes are safe for Pinecone data-plane operations (upsert, query, fetch, delete-by-id, update), which are idempotent. gRPC's defaults differ from REST's: `max_retries=5`, `backoff_factor=0.1`, `max_wait=60.0`. Backoff uses the same decorrelated jitter as HTTP, except the first retry draws from a wider window (`10 * backoff_factor`). `RetryConfig.retryable_status_codes` carries HTTP statuses and is ignored on the gRPC channel, but applies to `GrpcIndex`'s REST-backed methods (`upsert_records`, `search`, the import methods).

## Response Objects

Access patterns for the most common response types:

```python
# QueryResponse — from index.query()
results = index.query(vector=[0.012, -0.087, 0.153], top_k=5)  # 1536-dim vector
for match in results.matches:
    print(match.id, match.score)    # id and similarity score
    print(match.values)             # vector values (if include_values=True)
    print(match.metadata)           # metadata dict (if include_metadata=True)

# SearchDocumentsResponse — from index.documents.search() on a document index
results = index.documents.search(namespace="movies-en", top_k=5, score_by=[...],
                                 include_fields=["title"])
for doc in results.matches:
    print(doc.id, doc.score)        # id and similarity score
    print(doc.title)                # a field named in include_fields; also doc["title"]
    print(doc.get("year"))          # None if absent (fields not in include_fields are absent)

# SearchRecordsResponse — from index.search() on a legacy integrated index
results = index.search(namespace="products", top_k=5, inputs={"text": "..."})
for hit in results.result.hits:
    print(hit.id, hit.score)        # id and similarity score
    print(hit.fields)               # record fields dict

# EmbeddingsList — from pc.inference.embed()
embeddings = pc.inference.embed(model="multilingual-e5-large", inputs=["text"])
for embedding in embeddings:
    print(embedding.values)         # list of floats
```

## Common Mistakes

- **Calling `pc.upsert()` instead of `index.upsert()`** — upsert, query, fetch, and delete are on the `Index` object, not on `Pinecone`. Use `index = pc.index("name")` first.
- **Not waiting for index readiness** — a freshly created index is not immediately ready. Use `pc.indexes.describe("name")` and check `status.ready` before upserting. By default, `pc.indexes.create()` polls until the index is ready. Pass `timeout=-1` to return immediately without waiting.
- **Forgetting the namespace** — vectors in different namespaces are isolated. If you upsert to `namespace="articles-en"` but query without specifying a namespace, you query the default (`""`) namespace and get no results.
- **Mismatched vector dimensions** — the vector length in upsert and query must match the index's `dimension`. The API returns an error if they differ.
- **Using `from pinecone import Index` directly** — `Index` requires a host URL. Use `pc.index("name")` to resolve the host automatically.

## Changing this repository

This section is for work on the SDK itself, not for programs that use it.

- Tests in `tests/unit/architecture/` record design decisions. They are separate from the unit tests and run as their own CI check, `Architecture`.
- If one fails, your change breaks the SDK's design. Change your code, not the test.
- Do not edit a file in that directory, including exemption lists, unless the task explicitly asks for a design change, and say so in the pull request. Deleting an exemption that no longer applies is right. If it is listed in a file under `tests/unit/architecture/`, the pull request then needs a maintainer to add the `architecture-change` label.
- Read the rules, with an example of each to copy, in `tests/unit/architecture/README.md` before you add a method, a resource, a model or an exception.
- Run them with `uv run pytest tests/unit/architecture -q`. See `CONTRIBUTING.md` for the other checks.
