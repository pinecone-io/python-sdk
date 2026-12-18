# Working with namespaces

Namespaces are logical partitions within a Pinecone index. Records in different
namespaces are completely isolated: a query in one namespace never returns results from
another, and there is no operation that searches every namespace at once.

Common uses include separating data by customer, language, environment (staging vs.
production), or data version.

Every operation that accepts a `namespace` defaults it to `""`, the empty string, which
addresses the index's default namespace. That default is where the isolation rule bites:

:::{warning}
Writing to a namespace and then reading without naming it is the most common way to
"lose" data in Pinecone. The read succeeds, searches the default namespace `""`, and
returns nothing.

```python
index.upsert(vectors=[("article-101", [0.012, -0.087, 0.153])], namespace="articles-en")

index.query(vector=[0.012, -0.087, 0.153], top_k=10)
# -> matches == [], because this queried the default namespace ""

index.query(vector=[0.012, -0.087, 0.153], top_k=10, namespace="articles-en")
# -> the vector that was written
```

Nothing is raised and nothing is logged, so if a query comes back empty against an index
you know holds data, check the `namespace` on the write and the read before anything
else. {meth}`~pinecone.index.Index.describe_index_stats` lists every namespace with its vector
count, which settles the question in one call.
:::

Vectors on this page are written as three floats so they fit the page. Pass your index's
full `dimension`.


## Upsert into a namespace

Pass `namespace` to {meth}`~pinecone.index.Index.upsert` to write vectors into a specific partition:

```python
from pinecone import Pinecone, Vector

pc = Pinecone(api_key="your-api-key")
index = pc.index("product-search")

index.upsert(
    vectors=[
        Vector(id="product-001", values=[0.012, -0.087, 0.153]),
        Vector(id="product-002", values=[0.045, 0.021, -0.064]),
    ],
    namespace="catalog-us",
)
```

Vectors upserted without a `namespace` go into the default namespace `""`. The namespace
does not have to exist first: the write creates it.


## Query within a namespace

Pass `namespace` to {meth}`~pinecone.index.Index.query` to restrict the search to a single partition:

```python
response = index.query(
    vector=[0.012, -0.087, 0.153],
    top_k=10,
    namespace="catalog-us",
)
for match in response.matches:
    print(match.id, match.score)
```

`response.namespace` names the namespace that was searched, and reads `""` for the
default one — useful when the namespace came from a variable and you want the response
to confirm it.

### Query across multiple namespaces

There is no "search everything" flag, but {meth}`~pinecone.index.Index.query_namespaces` runs
one query per namespace in parallel and merges the results into a single ranking. It
needs `metric` because merging scores from separate namespaces means knowing whether
higher or lower is closer:

```python
results = index.query_namespaces(
    vector=[0.012, -0.087, 0.153],
    namespaces=["catalog-us", "catalog-eu", "catalog-ap"],
    metric="cosine",
    top_k=10,
)
for match in results.matches:
    print(match.id, match.score)
```


## Manage namespaces with `index.namespaces`

Listing, describing, creating, and deleting namespaces goes through the
{attr}`index.namespaces <pinecone.index.Index.namespaces>` resource, on
{class}`~pinecone.index.Index`, {class}`~pinecone.async_client.async_index.AsyncIndex`,
and {class}`~pinecone.grpc.GrpcIndex` alike. The flat methods it replaces, such as
`index.list_namespaces()` and `index.create_namespace()`, still work and take the same
arguments, but they are deprecated.

## List namespaces

{meth}`index.namespaces.list() <pinecone.client.namespaces.Namespaces.list>` yields one {class}`~pinecone.models.namespaces.models.ListNamespacesResponse`
per page, following pagination automatically:

```python
for page in index.namespaces.list():
    for ns in page.namespaces:
        print(ns.name, ns.record_count)
```

Each {class}`~pinecone.models.namespaces.models.NamespaceDescription` carries `name`,
`record_count`, and `size_bytes`. When the namespace restricts which metadata fields are
indexed, it also carries `schema` and `indexed_fields`. The default namespace is listed as
`__default__`, not `""`.

`size_bytes` is approximate, and a `0` can mean the server reported no size rather than
that the namespace is empty.

Filter by prefix to list a subset of namespaces:

```python
for page in index.namespaces.list(prefix="catalog-"):
    for ns in page.namespaces:
        print(ns.name)
```

For a single page without automatic pagination, use
{meth}`index.namespaces.list_paginated() <pinecone.client.namespaces.Namespaces.list_paginated>`:

```python
page = index.namespaces.list_paginated(limit=50)
for ns in page.namespaces:
    print(ns.name, ns.record_count)

# Fetch the next page manually
if page.pagination and page.pagination.next:
    next_page = index.namespaces.list_paginated(
        limit=50,
        pagination_token=page.pagination.next,
    )
```


## Delete all vectors in a namespace

{meth}`~pinecone.index.Index.delete` with `delete_all=True` removes every vector in a namespace
without deleting the namespace itself:

```python
index.delete(delete_all=True, namespace="catalog-staging")
```

Alternatively, {meth}`index.namespaces.delete() <pinecone.client.namespaces.Namespaces.delete>` removes the namespace and all its
vectors:

```python
index.namespaces.delete(name="catalog-staging")
```


## Describe a namespace

{meth}`index.namespaces.describe() <pinecone.client.namespaces.Namespaces.describe>` returns metadata for a single namespace:

```python
ns = index.namespaces.describe(name="catalog-us")
print(ns.name)
print(ns.record_count)
print(ns.size_bytes)
```

On an index created with `dimension`/`metric`, pass `__default__` to describe the
namespace that requests address when they omit one:

```python
ns = index.namespaces.describe(name="__default__")
```

`namespaces.describe()` is rate limited per index, so fanning out calls for many namespaces
raises {exc}`~pinecone.errors.exceptions.RateLimitError`. To describe more than one, use
{meth}`index.namespaces.list() <pinecone.client.namespaces.Namespaces.list>`, which returns a page of descriptions per
request.


## Create a namespace

Creating a namespace explicitly is **optional**: upserting into a name that does not
exist yet creates it. {meth}`index.namespaces.create() <pinecone.client.namespaces.Namespaces.create>` is for the case where you
want the namespace to exist before any data lands in it, or where you want to configure
which metadata fields it indexes up front. It raises
{exc}`~pinecone.errors.exceptions.ConflictError` if the namespace already exists, so it
is not an idempotent "ensure exists".

```python
ns = index.namespaces.create(
    name="catalog-us",
    schema={"fields": {"category": {"filterable": True}}},
)
print(ns.name, ns.record_count)
```

Every field listed in `schema["fields"]` must set `filterable: True`. To leave a field
unindexed, omit it from `fields`.

Omitting `schema` altogether is not the same as indexing
every field: the namespace inherits the index's own metadata-index configuration.
Supplying `schema` overrides that configuration for this namespace alone.

### Name rules

Namespace names follow these rules:

- Names must be non-empty ASCII without the NUL character.
- Names can be no longer than the API's maximum name length.
- `namespaces.create()` rejects `__default__`.

Names that break these rules raise {exc}`~pinecone.errors.exceptions.PineconeValueError`
before any request is sent, so the offending value is reported back to you rather than to
the server.

What `__default__` means depends on the index:

- On an index created with `dimension`/`metric`, it names the namespace requests address
  when they omit one, so it always exists.
- On a document index, it is an ordinary name. It exists once documents are upserted into
  it, and describing it before then raises {exc}`~pinecone.errors.exceptions.NotFoundError`.


## Serve reads from a stable name with namespace aliases

A namespace alias is a second name for a namespace. Reads that use the alias are served
from the namespace it points at, its target.

Your code keeps querying one name while you load new data into another namespace. Then one
call moves the alias there. Alias operations live on {attr}`index.namespace_aliases <pinecone.index.Index.namespace_aliases>`.

```python
index.upsert(vectors=[("product-001", [0.012, -0.087, 0.153])], namespace="catalog-2026-09")
index.namespace_aliases.create(name="catalog", target_namespace="catalog-2026-09")

results = index.query(vector=[0.012, -0.087, 0.153], top_k=10, namespace="catalog")
print(results.namespace)  # catalog-2026-09, the namespace that served the read

index.upsert(vectors=[("product-001", [0.045, 0.021, -0.064])], namespace="catalog-2026-10")
index.namespace_aliases.update(name="catalog", target_namespace="catalog-2026-10")
# Queries that start after update() returns are served from catalog-2026-10.
```

Things to know before you rely on one:

- **Only reads go through an alias.** Write to the target namespace instead.
  - An upsert that names an alias raises {exc}`~pinecone.errors.exceptions.ConflictError`
    with `reason` `"NAME_IN_USE_BY_ALIAS"`, because it would create a namespace under a name
    the alias holds.
  - An update or delete raises {exc}`~pinecone.errors.exceptions.FailedPreconditionError`
    with `reason` `"WRITE_TO_ALIAS"`.
- **Namespace calls don't see aliases.**
  - `namespaces.list()` and `describe_index_stats` list only namespaces.
  - `namespaces.describe()` or `namespaces.delete()` on an alias name raises
    `FailedPreconditionError` with `reason` `"NAMESPACE_OPERATION_ON_ALIAS"`.
  - Use {meth}`~pinecone.client.namespace_aliases.NamespaceAliases.describe` to see where an
    alias points.
- **Aliases and namespaces share one set of names.** An alias can't take the name of an
  existing namespace, and no namespace can be created under an alias's name later.
- **The target must be an active namespace.**
  {meth}`~pinecone.client.namespace_aliases.NamespaceAliases.create` and
  {meth}`~pinecone.client.namespace_aliases.NamespaceAliases.update` raise
  `FailedPreconditionError` when the target doesn't exist, isn't active yet, or is itself
  an alias, and `reason` says which. Pass `__default__` for the default namespace.
- **Create, update and delete wait until every read sees the change,** so they take
  longer than other calls.
  - Avoid per-call timeouts of only a few seconds. One that times out may still have
    applied.
  - An update is atomic: if the new target is rejected, the alias keeps its old one.
- **A namespace an alias points at can't be deleted.**
  {meth}`index.namespaces.delete() <pinecone.client.namespaces.Namespaces.delete>` raises `FailedPreconditionError` with
  `reason` `"NAMESPACE_TARGETED_BY_ALIAS"` until you repoint or delete those aliases.
- **Reads through a deleted alias return nothing, not an error.** Move readers off an
  alias before you delete it.

If aliases aren't available on an index, every alias call raises
{exc}`~pinecone.errors.exceptions.ServiceError` with `status_code` 501 and `reason`
`"NAMESPACE_ALIASES_NOT_ENABLED"`. That is a property of the index, not an outage, and
retrying won't help.

### Make alias setup safe to rerun

The SDK retries a request that fails in transit (see {doc}`/guides/retries`), so a
`create` whose first attempt succeeded can come back as a conflict. Treat a conflict that
names your target as success:

```python
from pinecone import ConflictError

try:
    index.namespace_aliases.create(name="catalog", target_namespace="catalog-2026-09")
except ConflictError as e:
    existing = (e.details or {}).get("target_namespace")
    if e.reason != "ALIAS_ALREADY_EXISTS" or existing != "catalog-2026-09":
        raise
```

Calling `update` again with the same target is harmless; only `updated_at` changes. A
`delete` that raises {exc}`~pinecone.errors.exceptions.NotFoundError` leaves the alias
gone either way.

### List and inspect aliases

{meth}`~pinecone.client.namespace_aliases.NamespaceAliases.list` walks every page of
aliases. Filter by `prefix`, or by `target_namespace` to find the aliases that point at
one namespace:

```python
for page in index.namespace_aliases.list(target_namespace="catalog-2026-09"):
    for alias in page:
        print(alias.name, alias.updated_at)
```

Each {class}`~pinecone.models.namespaces.models.NamespaceAliasDescription` carries `name`,
`target_namespace`, `created_at` and `updated_at`. `updated_at` advances on every update.
{meth}`~pinecone.client.namespace_aliases.NamespaceAliases.describe` returns one alias by
name.


## See also

- {doc}`/how-to/vectors/upsert-and-query`: upsert and query operations
- {doc}`/how-to/vectors/bulk-import`: loading a namespace from cloud storage
- {class}`~pinecone.index.Index`: full data plane client reference
- {class}`~pinecone.client.namespaces.Namespaces`: the `index.namespaces` resource reference
- {class}`~pinecone.models.namespaces.models.ListNamespacesResponse`: list namespaces response model
- {class}`~pinecone.models.namespaces.models.NamespaceDescription`: namespace metadata model
- {class}`~pinecone.client.namespace_aliases.NamespaceAliases`: namespace alias operations
- {class}`~pinecone.models.namespaces.models.NamespaceAliasDescription`: namespace alias model
