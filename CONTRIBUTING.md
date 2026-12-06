# Contributing

- **Index client API shape:** put new data-plane operations under a resource property (`index.documents`, `index.namespaces`, `index.namespace_aliases`), not as top-level methods on `Index`, `AsyncIndex` or `GrpcIndex`. `tests/unit/tooling/test_index_client_methods.py` enforces this against `tests/unit/tooling/index_client_methods.txt`; adding a name there needs human code-owner approval, and agents must not add names on their own.
