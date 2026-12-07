## Problem
- A batched vector upsert reported a whole batch as failed when the server rejected it as too large.
- At 1536 dimensions that happens with no metadata at all.

## Solution
- The size matcher also accepts the 400 the vector upsert route sends.
- A rejected batch is split in half and each half resent, so every vector lands.
  - Only a single vector that is over the limit by itself is reported as failed.

## User impact
```python
# A code block is never linted, however long its lines are. This comment runs on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on, well past any sentence limit, without a single period to stop it.
response = index.upsert(vectors=vectors_1536d, batch_size=500, namespace="articles")
```

## Concepts used
| Concept | Where | In plain words |
| --- | --- | --- |
| Recursion | `send_halving(batch, client, limit, deadline, on_rejected, on_sent, on_failed, retry_config, total_timeout)` | A function that calls itself on each half. |

## Notes for reviewers
- Start with `pinecone/_internal/bulk/split.py`.

## Testing / Evidence
- `pytest tests/unit/test_vector_upsert_size_split.py` passes.
- The end-to-end script lands all 1000 vectors over REST and gRPC.

<!-- CURSOR_SUMMARY -->
---

> [!NOTE]
> **Low Risk**
> Bot summaries are appended as a blockquote, which is skipped. This one runs on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on and on, well past the limit. It has many sentences. One. Two. Three. Four. Five. Six.
<!-- /CURSOR_SUMMARY -->
