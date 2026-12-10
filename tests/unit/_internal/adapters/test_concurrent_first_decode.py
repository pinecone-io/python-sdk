"""Concurrent first-use decoding of response models must not crash the process."""

from __future__ import annotations

import subprocess
import sys
import textwrap

# Runs in a fresh interpreter so the IndexModel decoder has never been built.
# A very short GIL switch interval makes the threads interleave inside
# msgspec's type inspection; msgspec < 0.23 segfaults here on nearly every run.
_SCRIPT = textwrap.dedent(
    """
    import sys
    import threading

    from pinecone._internal.adapters.indexes_adapter import IndexesAdapter

    payload = (
        b'{"name": "idx", "host": "idx-abc.svc.pinecone.io",'
        b' "status": {"ready": true, "state": "Ready"},'
        b' "deletion_protection": "disabled", "schema": {"fields": {}},'
        b' "deployment": {"deployment_type": "managed", "cloud": "aws",'
        b' "region": "us-east-1"}}'
    )
    sys.setswitchinterval(1e-6)
    n = 16
    barrier = threading.Barrier(n)
    results = []

    def decode():
        barrier.wait()
        results.append(IndexesAdapter.to_index_model(payload).name)

    threads = [threading.Thread(target=decode) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["idx"] * n, results
    """
)


def test_concurrent_first_decode_does_not_crash() -> None:
    proc = subprocess.run(  # noqa: S603 — fixed argv, sys.executable is trusted
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
