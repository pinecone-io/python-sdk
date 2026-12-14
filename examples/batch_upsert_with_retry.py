"""
Example: Batch Upsert with Automatic Retry

This example demonstrates how to implement robust retry logic around
Pinecone batch upsert operations. When working with large vectors,
network hiccups or temporary API throttling can cause individual
batches to fail. The helpers here make it easy to retry safely.

Key concepts:
  - Idempotent upsert: re-sending the same vectors with the same IDs is safe
  - Retry with exponential backoff
  - Splitting failed batches into smaller chunks for retry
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


# ---------------------------------------------------------------------------
# Retry helper with batch splitting
# ---------------------------------------------------------------------------
def upsert_with_retry(
    index,
    vectors: Iterable[tuple[str, list[float]] | tuple[str, list[float], dict[str, Any]]],
    namespace: str = "",
    max_retries: int = 3,
    base_delay: float = 1.0,
    initial_batch_size: int = 100,
) -> dict:
    """
    Upsert vectors with automatic retry and dynamic batch splitting.

    Strategy:
      1. Split vectors into batches of `initial_batch_size`
      2. On failure, halve the batch size and retry the failed portion
      3. After `max_retries` attempts with batch size 1, raise

    This handles transient errors like:
      - 429 Rate limits
      - 5xx Server errors
      - Network timeouts
    """
    all_vectors = list(vectors)
    total = len(all_vectors)
    print(f"[Upsert] Starting upsert of {total} vectors into namespace='{namespace}'")

    results = {"upserted_count": 0, "batches_success": 0, "batches_failed": 0}

    batch_size = initial_batch_size
    i = 0

    while i < total:
        batch = all_vectors[i : i + batch_size]
        attempt = 0

        while attempt < max_retries:
            try:
                resp = index.upsert(vectors=batch, namespace=namespace)
                print(f"[Upsert] Batch {i // batch_size + 1} ({len(batch)} vectors) OK")
                results["upserted_count"] += len(batch)
                results["batches_success"] += 1
                i += len(batch)
                break

            except Exception as e:
                attempt += 1
                msg = str(e).lower()

                # Check if retryable
                retryable = any(
                    kw in msg
                    for kw in ("rate", "429", "timeout", "connection", "server", "500", "502", "503", "504")
                )

                if not retryable:
                    print(f"[Upsert] Non-retryable error: {e}")
                    results["batches_failed"] += 1
                    raise

                # If batch still has >1 vector and we've tried at least once, split it
                if len(batch) > 1 and attempt >= 1:
                    new_size = max(1, len(batch) // 2)
                    print(
                        f"[Upsert] Batch of {len(batch)} failed, splitting to size {new_size}. "
                        f"Attempt {attempt}/{max_retries}: {e}"
                    )
                    batch_size = new_size
                    batch = all_vectors[i : i + batch_size]
                    continue

                # Full backoff for last attempt
                if attempt >= max_retries:
                    print(f"[Upsert] Exhausted retries: {e}")
                    results["batches_failed"] += 1
                    raise

                delay = base_delay * (2 ** (attempt - 1))
                print(
                    f"[Upsert] Retryable error (attempt {attempt}/{max_retries}): {e}. "
                    f"Backing off {delay:.1f}s..."
                )
                time.sleep(delay)
        else:
            # Shouldn't reach here, but safety net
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
