# Architecture tests

Each test here holds one design rule of the SDK. A failure marked `DESIGN CONSTRAINT` means the code breaks the design, so change the code and not the test. It names its rule by number. Find it below.

A failure marked `CHECKER ERROR` means the check stopped before it could judge the design. Fix the error it prints.

## Design rules

### Rule 1: operations live on resource objects, not on the client

Enforced by: `test_index_client_methods.py`, `test_pinecone_client_methods.py`.

### Rule 2: resources load on first use and are cached

Enforced by: `test_import_layers.py` (contract C7).

### Rule 3: sync, async and gRPC clients offer the same methods

Not enforced by a test in this directory yet.

### Rule 4: imports point one way

Enforced by: `test_import_layers.py` (contracts C1, C3 and C5).

### Rule 5: one HTTP client and one JSON encoder send every request

Enforced by: `test_no_orjson.py`.

### Rule 6: the server decides which values are valid

Enforced by: `test_open_response_fuzz.py`.

### Rule 7: every SDK failure is a PineconeError

Enforced by: `test_library_raises_pinecone_errors.py`.

### Rule 8: calls are keyword-only, and data-plane requests take timeout=

Not enforced by a test in this directory yet.

### Rule 9: old names forward to their replacement and do nothing else

Enforced by: `test_flat_shim_no_translation_logic.py`.

### Rule 10: list() on a new resource returns a paginator over every item

Not enforced by a test in this directory yet.

### Rule 11: import pinecone stays cheap

Enforced by: `test_import_budget.py`, `test_module_level_import_ban.py`, `test_declared_dependencies.py`, `test_lazy_dir.py`, `test_lazy_models_exports.py`.

### Rule 12: responses are msgspec structs that share to_dict()

Not enforced by a test in this directory yet.

### Rule 13: API versions, hosts and paths come from one place

Enforced by: `test_hosts_and_schemes.py`, `test_api_version_literals.py`, `test_path_param_encoding_scan.py`.

### Rule 14: waiting uses the shared helper

Not enforced by a test in this directory yet.

### Rule 15: unit tests are sealed, and every API operation has a conformance test

Not enforced by a test in this directory yet.

## Supporting rules

### Rule S1: every internal helper has a caller

Enforced by: `test_orphaned_helpers.py`.

### Rule S2: public type hints resolve at runtime

Enforced by: `test_public_type_hints_resolve.py`.

### Rule S3: every check in this directory explains its failure

Enforced by: `test_failure_messages.py`.
