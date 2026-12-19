"""
Example: Batch Upsert with Automatic Retry

This example demonstrates how to implement robust retry logic around
Pinecone batch upsert operations. When working with large vectors,
network hiccups or temporary API throttling can cause individual
batches to fail. The helpers here make it easy to retry safely.

Key concepts:
  - Idempotent upsert: re-sending the same vectors with the same IDs is safe
  - Retry with exponential backoff (including after splitting a batch)
  - Splitting oversized / repeatedly failing batches without permanently
    shrinking the batch size used for the rest of the ingest
  - Exhausted retries raise instead of silently skipping vectors
"""

import os
import time
from typing import Any, Iterable

from dotenv import load_dotenv

load_dotenv()

from pinecone import Pinecone, ServerlessSpec

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_KEY = os.getenv("PINECONE_API_KEY", "your-api-key")
INDEX_NAME = os.getenv("PINECONE_INDEX", "example-index")
DIMENSION = int(os.getenv("PINECONE_DIMENSION", "1536"))

Vector = tuple[str, list[float]] | tuple[str, list[float], dict[str, Any]]


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------
def _classify_error(e: Exception) -> tuple[bool, bool]:
    """Return ``(is_recoverable, is_oversized)`` for an upsert failure.

    Exception type and HTTP status are checked before message substrings:
    ``PineconeTimeoutError`` messages such as "request timed out" do not
    contain the word "timeout" and would otherwise be treated as permanent.
    """
    status = getattr(e, "status_code", None)
    if status is None:
        status = getattr(getattr(e, "response", None), "status_code", None)

    name = type(e).__name__.lower()
    msg = str(e).lower()

    # An oversized *vector* upsert can also come back as HTTP 400 with
    # "exceeds the maximum supported size", not just a 413. It must be split
    # rather than treated as a permanent failure.
    oversized = (
        status == 413
        or "toolarge" in name
        or "payloadtoolarge" in name
        or any(
            kw in msg
            for kw in (
                "payload too large",
                "request entity too large",
                "request too large",
                "batch too large",
                "exceeds the maximum supported size",
                "exceeds the maximum",
                "maximum supported size",
            )
        )
    )

    # PineconeConnectionError and "server disconnected" are transient even
    # when no "connection" substring appears in the message.
    timed_out = "timeout" in name or "timed out" in msg or "timeout" in msg
    connection = "connection" in name or any(
        kw in msg for kw in ("connection", "disconnected", "server")
    )
    transient = (
        timed_out
        or connection
        or status in (429, 500, 502, 503, 504)
        or any(
            kw in msg
            for kw in (
                "rate limit",
                "429",
                "temporarily",
                "server error",
                "502",
                "503",
                "504",
            )
        )
    )
    return (transient or oversized), oversized


def _upsert_chunk(
    index,
    chunk: list[Vector],
    namespace: str,
    max_retries: int,
    base_delay: float,
) -> int:
    """Upsert ``chunk``, splitting or backing off on recoverable failures.

    Split sizes are local to this chunk, so one transient failure never
    shrinks the batch size of later chunks. Every failure (including a split)
    waits before the next request, and exhausting the budget always raises.
    """
    pending: list[list[Vector]] = [list(chunk)]
    upserted = 0

    while pending:
        current = pending.pop(0)
        attempt = 0
        while True:
            try:
                index.upsert(vectors=current, namespace=namespace)
                print(f"[Upsert] {len(current)} vectors OK")
                upserted += len(current)
                break
            except Exception as e:
                recoverable, oversized = _classify_error(e)
                if not recoverable:
                    print(f"[Upsert] Non-recoverable error: {e}")
                    raise

                # A payload-size rejection must be split immediately, and any
                # multi-vector batch is split after the first failed attempt.
                if len(current) > 1 and (oversized or attempt >= 1):
                    half = max(1, len(current) // 2)
                    print(
                        f"[Upsert] Batch of {len(current)} failed, splitting into "
                        f"{half} + {len(current) - half}: {e}"
                    )
                    pending = [current[:half], current[half:]] + pending
                    time.sleep(base_delay * (2 ** min(attempt, 6)))
                    break

                attempt += 1
                if attempt > max_retries:
                    print(f"[Upsert] Exhausted retries for {len(current)} vectors: {e}")
                    raise

                delay = base_delay * (2 ** (attempt - 1))
                print(
                    f"[Upsert] Retryable error (attempt {attempt}/{max_retries}): {e}. "
                    f"Backing off {delay:.1f}s..."
                )
                time.sleep(delay)

    return upserted


def upsert_with_retry(
    index,
    vectors: Iterable[Vector],
    namespace: str = "",
    max_retries: int = 3,
    base_delay: float = 1.0,
    initial_batch_size: int = 100,
) -> dict:
    """
    Upsert vectors with automatic retry and dynamic batch splitting.

    Strategy:
      1. Split vectors into batches of `initial_batch_size`
      2. On a recoverable failure, back off, then halve the failing portion
      3. After `max_retries` attempts on a single vector, raise

    This handles transient errors like 429 rate limits, 5xx server errors,
    network timeouts and oversized payloads (413), without ever dropping a
    vector or silently returning a partial ingest.
    """
    all_vectors = list(vectors)
    total = len(all_vectors)
    print(f"[Upsert] Starting upsert of {total} vectors into namespace='{namespace}'")

    results = {"upserted_count": 0, "batches_success": 0, "batches_failed": 0}

    batch_size = max(1, initial_batch_size)
    i = 0

    while i < total:
        batch = all_vectors[i : i + batch_size]
        try:
            count = _upsert_chunk(index, batch, namespace, max_retries, base_delay)
        except Exception:
            results["batches_failed"] += 1
            raise
        results["upserted_count"] += count
        results["batches_success"] += 1
        i += len(batch)

    print(
        f"[Upsert] Done. {results['upserted_count']} vectors upserted, "
        f"{results['batches_success']} batches succeeded, {results['batches_failed']} failed"
    )
    return results


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------
def example():
    pc = Pinecone(api_key=API_KEY)

    # Create index if it doesn't exist
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        print(f"[Init] Creating index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    index = pc.Index(INDEX_NAME)

    # Build some dummy vectors (in real use, these come from an embedding model)
    import random

    random.seed(42)
    vectors = [
        (f"doc-{i}", [random.uniform(-1, 1) for _ in range(DIMENSION)])
        for i in range(500)
    ]

    upsert_with_retry(
        index,
        vectors,
        namespace="my-namespace",
        max_retries=3,
        base_delay=2.0,
        initial_batch_size=100,
    )


if __name__ == "__main__":
    example()
