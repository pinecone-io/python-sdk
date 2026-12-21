# Contributing

- **Index client API shape:** put new data-plane operations under a resource property (`index.documents`, `index.namespaces`, `index.namespace_aliases`), not as top-level methods on `Index`, `AsyncIndex` or `GrpcIndex`. `tests/unit/architecture/test_index_client_methods.py` enforces this against `tests/unit/architecture/index_client_methods.txt`; adding a name there needs human code-owner approval, and agents must not add names on their own.
- **Pinecone client API shape:** put new control-plane operations under a resource property (`pc.indexes`, `pc.collections`, `pc.backups`, `pc.restore_jobs`, `pc.backup_schedules`, `pc.inference`, `pc.assistants`, or a new one), not as top-level methods on `Pinecone`, `AsyncPinecone` or `PineconeGRPC`. `tests/unit/architecture/test_pinecone_client_methods.py` enforces this against `tests/unit/architecture/pinecone_client_methods.txt`; adding a name there needs human code-owner approval, and agents must not add names on their own.
- **No code comments:** CI fails on any comment in a Python file that is not a tool directive such as `# noqa` or `# type: ignore[...]`; carry the meaning in a name, a type or a docstring instead.
  - Run `python3 scripts/check_comments.py` to check locally. Its docstring lists the allowed directives.
  - Its `PENDING` tuple names the paths that still hold comments. Remove a path from it once you clean that path.
- **Prose lint:** CI runs Vale over `docs/`, `README.md` and public docstrings. To run it locally, see "Prose lint (Vale)" in `docs/README.md`.
  - Vale also runs on each PR description, which must be bullets rather than long paragraphs, with short headings and table cells.
  - The rules are the `SDKProse` and `SDKPullRequest` styles from [pinecone-io/sdk-styleguide](https://github.com/pinecone-io/sdk-styleguide). Run `vale sync` once to download them.
