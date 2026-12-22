# Upgrading from 11.0 to 11.1

`11.1.0` adds rank fusion to `documents.search`: pass `fusion=RrfFusion()` to
merge the rankings of several `score_by` clauses. See
[Combine clauses](../how-to/documents/search.md#combine-clauses).

11.1 removes nothing and deprecates nothing. Clauses built from the clause
classes, such as `TextQuery` and `DenseVectorQuery`, behave as they did in
`11.0.0`, with one exception: `11.0.0` refused a `Decimal` in one with
`PineconeTypeError`, and `11.1.0` sends it as a number, as described
[below](#v11-1-unencodable-values). The other `documents.search` changes below
affect `score_by` clauses written as dicts.

The assistant methods that wait also
[check their `timeout` before sending](#v11-1-assistant-waits).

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
- [`SearchDocumentsRequest` keeps a dict it can't convert as a dict](#v11-1-search-request)
- [Assistant waits reject a negative `timeout`](#v11-1-assistant-waits)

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

A dict clause holding a value JSON can't encode, such as `bytes`, raises
`PineconeTypeError` before sending, and the message names where the value
sits, such as `score_by[0].query`. `11.0.0` raised `PineconeValueError`, so a
handler for `PineconeValueError` no longer catches it; `except PineconeError`
catches both.

A `Decimal` in a `score_by` clause, written as a dict or built from a class,
or in a dict `fusion` is sent as a number: an int when it is a whole number,
and a float otherwise. A vector read from a source that returns `Decimal` needs
no conversion:

```python
from decimal import Decimal

values = [Decimal("0.012"), Decimal("-0.087"), Decimal("0.153")]  # 1536-dim vector

index.documents.search(
    namespace="products",
    top_k=5,
    score_by=[{"type": "dense_vector", "field": "embedding", "values": values}],
)
```

A `Decimal` too large for a float is refused as a non-finite value, with
`PineconeValueError` naming its path.
A `Decimal` in `filter` still raises `PineconeTypeError`, as in `11.0.0`.

(v11-1-search-request)=
## `SearchDocumentsRequest` keeps a dict it can't convert as a dict

This affects only code that builds a `SearchDocumentsRequest` itself. A dict in
its `score_by` that holds exactly what the clause class for its `type` sends
becomes that class, as in `11.0.0`: `request.score_by[0].query` reads it, and the
request equals one built from clause classes. The same goes for a dict `fusion`
and `RrfFusion`.

Any other dict whose `type` names a clause class stays a dict, where `11.0.0`
converted it or raised:

- A dict with a key the SDK doesn't define.
- A default written out, such as `"alias": None`.
- An older spelling, such as `field` on a `text` clause.
- A value the class would change, such as integer `values` on a `dense_vector`
  clause.
- A `dense_vector`, `sparse_vector`, `embed` or `sparse_embed` clause that shares
  `score_by` with other clauses, with or without `fusion`.

Such an entry is a `ClauseDict`: a dict that equals the dict you wrote and also
reads each field the clause class defines as an attribute. Read an extra key by
key, as in `request.score_by[0]["boost"]`, and a defined field either way, as in
`request.score_by[0].query`. An attribute for a field the dict lacks raises
`AttributeError`. Dict methods keep their names, so read a `dense_vector`
entry's vector as `request.score_by[0]["values"]`. A dict with an unknown
`type`, or none, stays a plain dict. Either way, `documents.search` sends each
dict as you wrote it, apart from the `Decimal` conversion above.

```python
from pinecone import SearchDocumentsRequest, TextQuery

request = SearchDocumentsRequest(
    score_by=[{"type": "text", "fields": ["title"], "query": "trail"}], top_k=5
)
print(request.score_by[0].query)  # trail

typed = SearchDocumentsRequest(score_by=[TextQuery(fields=["title"], query="trail")], top_k=5)
print(request == typed)  # True

boosted = SearchDocumentsRequest(
    score_by=[{"type": "text", "fields": ["title"], "query": "trail", "boost": 2}], top_k=5
)
print(boosted.score_by[0]["boost"])  # 2
print(boosted.score_by[0].query)  # trail
```

(v11-1-assistant-waits)=
## Assistant waits reject a negative `timeout`

`create`, `delete`, `upload_file` and `delete_file` on `pc.assistants` raise
`PineconeValueError` for a negative `timeout` other than `-1`, before sending
anything. `11.0.0` sent the request, so the assistant or file was created or
deleted anyway, and then raised `PineconeTimeoutError` unless its first status
check found the work finished. The same applies to `AsyncPinecone`.

```python
pc.assistants.create(name="research-assistant", timeout=-5)
# PineconeValueError: timeout must be None (wait indefinitely), -1 (do not wait), or a non-negative number of seconds, got -5. Pass -1 to skip waiting.
```

These calls also stop waiting at the deadline. `11.0.0` slept a full polling
interval even when less time was left, so `delete` with `timeout=6` gave up after
about 10 seconds.
