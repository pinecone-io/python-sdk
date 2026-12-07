## Problem
- The vector upsert route rejects a request over the server's size limit with a **400**, not a 413, over REST and gRPC alike.
- A batched vector upsert (`upsert(..., batch_size=N)`, `upsert_from_dataframe`) halved and resent a batch only on a 413. It reported a whole batch rejected with that 400 as failed. At 1536 dimensions that happens with no metadata at all.

## Solution
- `_is_payload_too_large` also matches a 400 whose message says the request "exceeds the maximum supported size". Every other 400 still fails at once.
- `Index`, `AsyncIndex` and `GrpcIndex` turn on halving for their batched vector upserts and for `upsert_from_dataframe`. A rejected batch is split in half and each half resent, recursively, so every vector lands. Only a single vector that is over the limit by itself is reported as failed.
- Docs, guides and docstrings describe the size limit without quoting a number, since the server owns it and it may change.
- Unchanged: the 400 "request size exceeds the maximum limit" that `documents.batch_upsert` already splits on is still matched. An unbatched `upsert` still sends one request and raises.

## User impact
```python
response = index.upsert(vectors=vectors_1536d, batch_size=500, namespace="articles")
# before
response.upserted_count   # 0
response.failed_items     # all 500, error "[400 INVALID_ARGUMENT] Request size ... exceeds the maximum supported size ..."
# after
response.upserted_count   # 500
response.has_errors       # False
```

## Python concepts used here
| Concept | Where | In plain words |
| --- | --- | --- |
| Hypothesis `@given` | `test_vector_upsert_size_split_property.py` | Instead of a few hand-picked inputs, the test runs many generated ones (vector sizes, size limits, batch sizes) and shrinks any failure to the smallest input that breaks it. |
| Module-scoped pytest fixture | `property_index`, `property_async_index`, `property_grpc_index` | One client is built once and shared by every generated example in the file, so each example measures the upsert, not client setup. |
| Recursion | `send_halving` in `split.py` | A rejected batch sends its two halves through the same function, which can halve them again, down to single vectors. |

## Notes for reviewers
- Reading order: `pinecone/_internal/bulk/split.py` (the matcher), then the one-line `split_on_payload_too_large=True` in each of the three clients, then `tests/unit/test_vector_upsert_size_split.py`.
- The tests drive a fake server that answers any request over 40 vectors with the server's size-limit 400 text. They cover REST sync and async, gRPC `upsert`, and `upsert_from_dataframe` on REST and gRPC.
- Verify: `pytest tests/unit/test_vector_upsert_size_split.py tests/unit/test_vector_upsert_size_split_property.py tests/unit/test_size_rejection_contract.py`, and `python scripts/e2e_upsert_size_split.py --minicone <path>` for the end-to-end run.
- A separate PR stacked on this one lowers `upsert_from_dataframe`'s default batch size to 100, so the common case doesn't need the split.

## Verification
The server answers an over-size vector upsert with HTTP 400 on REST and `INVALID_ARGUMENT` on gRPC, with a message saying the request "exceeds the maximum supported size"; that text is what the SDK matches. A rejected request writes nothing, so resending its halves cannot write a vector twice. `tests/unit/test_size_rejection_contract.py` pins the size-rejection messages the SDK recognises, over REST (through the real error parser) and gRPC, and checks that other 400s the same routes send never split. `tests/unit/test_vector_upsert_size_split_property.py` checks with Hypothesis, on the sync, async and gRPC paths against a fake server with a byte limit, that each vector lands exactly once, only single over-limit vectors fail, a batch of `n` costs at most `2n - 1` requests, non-size 400s never split, and an expired `total_timeout` leaves the rest `unsent`. `scripts/e2e_upsert_size_split.py` upserts 1000 vectors of 1536 dimensions at `batch_size=1000` through a size-enforcing proxy in front of the minicone simulator: REST and gRPC each land all 1000, and with the new message match removed both fail all 1000. The success path is unchanged within noise (medians before → after: in-process REST 445.7 → 446.4 ms, minicone REST 87.6 → 85.6 ms, minicone gRPC 81.8 → 77.9 ms). It was not run against a real staging index, since no staging project is configured for this work. A server-side request to answer an over-size upsert with a 413 and a stable error reason, so the SDK can stop matching message text, has been filed.

Covers the batched vector upsert request-size gap from #924, the larger change this was split from.
