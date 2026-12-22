"""Check an installed pinecone package: ``smoke_wheel.py VERSION IMPORT_CHECK [--native]``.

Run by the Python the wheel is installed into, as ``python -I`` so that nothing but
the installed package can answer ``import pinecone``. Runs on every Python a release
line supports, with only the standard library. ``--native`` also loads the Rust
extension and builds a channel with it, without connecting.
"""

from __future__ import annotations

import sys


def main(version: str, import_check: str, *flags: str) -> int:
    import pinecone

    if pinecone.__version__ != version:
        print(f"::error::the wheel reports version {pinecone.__version__}, expected {version}")
        return 1
    exec(import_check, {})  # noqa: S102
    if "--native" in flags:
        from pinecone._grpc import GrpcChannel

        GrpcChannel(
            endpoint="https://example.invalid:443",
            api_key="test-key",
            api_version="2025-10",
            version="0.0.0-smoke-test",
        )
    print(f"OK: pinecone {version} on Python {sys.version.split()[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
