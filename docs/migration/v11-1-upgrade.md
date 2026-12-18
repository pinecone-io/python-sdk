# Upgrading from 11.0 to 11.1

`11.1.0` adds rank fusion to `documents.search`: pass `fusion=RrfFusion()` to
merge the rankings of several `score_by` clauses. See
[Combine clauses](../how-to/documents/search.md#combine-clauses).

11.1 removes nothing and deprecates nothing. Clauses built from the clause
classes, such as `TextQuery` and `DenseVectorQuery`, behave as they did in
`11.0.0`. The changes below affect `score_by` clauses written as dicts.

Coming from `10.x`? Read [Migrating to V11](v11-migration.md) first, then this
page.

The snippets run in order against one client. `product-search` is a document
index whose schema declares `title` as a `string` field with full-text search
and `embedding` as a dense vector field:

```python
from pinecone import Pinecone

pc = Pinecone(api_key="your-api-key")
index = pc.index("product-search")
```

## Contents

- [A dict `score_by` clause is sent as written](#v11-1-dict-score-by)
- [Values JSON can't encode raise `PineconeTypeError`](#v11-1-unencodable-values)
- [`SearchDocumentsRequest` keeps dict clauses as dicts](#v11-1-search-request)

(v11-1-dict-score-by)=
## A dict `score_by` clause is sent as written

`documents.search` sends a dict `score_by` clause exactly as given, and the
server checks it. `11.0.0` checked a dict clause's keys and `type` before
sending and raised `PineconeValueError`, so a handler for `PineconeValueError`
around `documents.search` no longer catches these cases:

- An unknown key such as `boost` comes back as a server `INVALID_ARGUMENT`
  error, raised as `ApiError`, with a message that names the key.
- A key that belongs to another clause type, such as `values` on a `text`
  clause, is ignored by the API rather than rejected.
- A clause with no `type`, or a blank one, is sent, and the server decides
  whether to accept it.
- A clause missing a required key such as `query`, holding a value of the
  wrong type, with an empty `values` list, or setting both `field` and `fields`
  on a `text` clause is sent, and the server rejects it with an `ApiError`
  (`INVALID_ARGUMENT`).
- The older spellings, `field` on a `text` clause and a one-element `fields` on
  a `dense_vector`, `sparse_vector`, `embed` or `sparse_embed` clause, are sent
  as written and accepted. `11.0.0` rewrote them to the current spelling, and
  warned with `DeprecationWarning` for `field` on a `text` clause.
- A `dense_vector`, `sparse_vector`, `embed` or `sparse_embed` clause combined
  with another clause without `fusion=` is sent, and the server rejects it with
  an `ApiError` (`INVALID_ARGUMENT`). The same clauses built from the clause
  classes still raise `PineconeValueError` before sending.

**Before: `11.0.0`**

```python
# 11.0.0 behaviour
from pinecone import PineconeValueError

try:
    index.documents.search(
        namespace="products",
        top_k=5,
        score_by=[{"type": "text", "fields": ["title"], "query": "trail", "boost": 2}],
    )
except PineconeValueError as e:
    print(e)
# 'score_by[0]' (type 'text'): Object contains unknown field `boost`.
# Clauses of type 'text' accept the keys: type, query, fields.
```

**After: `11.1.0`**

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

(v11-1-unencodable-values)=
## Values JSON can't encode raise `PineconeTypeError`

A dict clause holding a value JSON can't encode raises `PineconeTypeError`
before sending, and the message names where the value sits, such as
`score_by[0].query`. `11.0.0` raised `PineconeValueError`, so a handler for
`PineconeValueError` no longer catches it; `except PineconeError` catches both.

A `Decimal` is one such value. `11.0.0` sent it as a float; `11.1.0` raises.
Convert it with `float()` before building the clause:

```python
from decimal import Decimal

values = [Decimal("0.012"), Decimal("-0.087"), Decimal("0.153")]  # 1536-dim vector

index.documents.search(
    namespace="products",
    top_k=5,
    score_by=[{"type": "dense_vector", "field": "embedding", "values": values}],
)
# PineconeTypeError: at score_by[0].values[0]: Request body cannot be JSON-encoded: value of type Decimal is not JSON-serializable.

index.documents.search(
    namespace="products",
    top_k=5,
    score_by=[
        {"type": "dense_vector", "field": "embedding", "values": [float(v) for v in values]}
    ],
)
```

(v11-1-search-request)=
## `SearchDocumentsRequest` keeps dict clauses as dicts

This affects only code that builds a `SearchDocumentsRequest` itself. A dict in
its `score_by` stays a dict; `11.0.0` converted it to the matching clause class.
So reading an entry's attribute, such as `request.score_by[0].query`, raises
`AttributeError`; read it as `request.score_by[0]["query"]`. A request built
from dicts no longer equals the same request built from clause classes:

```python
from pinecone import SearchDocumentsRequest, TextQuery

request = SearchDocumentsRequest(
    score_by=[{"type": "text", "fields": ["title"], "query": "trail"}], top_k=5
)
print(request.score_by[0]["query"])  # trail

typed = SearchDocumentsRequest(score_by=[TextQuery(fields=["title"], query="trail")], top_k=5)
print(request == typed)  # False
```
