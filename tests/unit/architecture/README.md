# Architecture tests

Each test here holds one design rule of the SDK. They are separate from the unit tests, and they run as a CI check of their own, `Architecture`.

**If one fails, your change breaks the design. Change your code, not the test.**

A failure marked `DESIGN CONSTRAINT` names the rule it breaks by number. Find it below.

A failure marked `CHECKER ERROR` means the check stopped before it could judge the design. Fix the error it prints.

Run them with:

```bash
uv run pytest tests/unit/architecture -q
```

## Changing a rule

- Don't edit a file in this directory, including an exemption list, unless the task explicitly asks for a design change. Say so in the pull request.
- Adding a name to `index_client_methods.txt` or `pinecone_client_methods.txt` also needs human code-owner approval. Agents must not add names on their own.
- A pull request that changes a file here fails the `Architecture label` check until a maintainer adds the `architecture-change` label. The same goes for `.github/CODEOWNERS`, the ruff import bans in `pyproject.toml`, the `Architecture` CI job, and the workflow and script of the label check itself.
- To propose a change, open an issue that names the rule and the case it does not fit.
- Deleting an exemption that no longer applies is right. If it is listed in a file under `tests/unit/architecture/`, the pull request then needs a maintainer to add the `architecture-change` label. The tests fail when one is left behind.

## Adding a check

- Declare `RULE = RULES["<key>"]` in the test module, and report findings with `enforce()` from `_rules.py`. It builds the failure message.
- Find subjects by walking the package, so ordinary feature work never needs an edit here.
- Read exemptions with the helpers in `_exemptions.py`, as described below.
- Include a deliberate violation that the check must catch, and fail when a scan finds nothing to check.

## Exemptions

An exemption takes one of two forms. Both need a reason, and both fail the check once they excuse nothing.

- **A line of code:** a marker on that line, `# sdk-lint: allow <name> - <reason>`. `MARKERS` in `_exemptions.py` lists the names and the files each check reads.
- **A name, such as a method or a class:** an entry in the check's table, written as `{name: reason}` in the test or as `name - reason` in a `.txt` file. Rule 15 reads its table, `COVERAGE_EXEMPTIONS`, from `scripts/api_coverage.py`.

`# docs-lint: allow <Rule>` is a different marker. It silences a prose rule in `scripts/lint_docstrings.py`.

## Design rules

### Rule 1: operations live on resource objects, not on the client

Put a new operation on a resource object reached through a client property. A new area of the API gets a new resource class. `Admin` follows the same rule.

- **Why:** It groups related operations, and it is what makes lazy loading possible. Moving a flat method after a release breaks callers.
- **Copy this:** `pc.backups.create()`, built by the `backups` property in `pinecone/_client.py`.
- **Exceptions:** The vector methods on the index clients (`upsert`, `query`, `fetch` and similar), `close()` and the `index()` factory stay on the client.
- **Enforced by:** `test_client_shape.py`, `test_index_client_methods.py`, `test_pinecone_client_methods.py`.

### Rule 2: resources load on first use and are cached

Import a resource class inside the property that returns it, store the instance on `self._<name>`, and return the same instance each time. Never import a resource at the top of a client module or a package `__init__.py`.

- **Why:** A program that only queries an index should not load every other resource.
- **Copy this:** The `backups` property in `pinecone/_client.py`.
- **Enforced by:** `test_import_layers.py` (contract C7), `test_import_budget.py`, `test_client_shape.py`.

### Rule 3: sync, async and gRPC clients offer the same methods

Add a method to the sync class, its `Async` twin and, where the operation has a gRPC form, the gRPC class in the same change. Names, parameters and defaults match.

- **Why:** People switch clients by adding `await`. A method missing from one client is found by a user.
- **Copy this:** `Backups` in `pinecone/client/backups.py` and `AsyncBackups` in `pinecone/async_client/backups.py`.
- **Exceptions:** The `EXEMPT` table in the test lists each deliberate difference, such as `documents`, which has no gRPC form.
- **Enforced by:** `test_client_parity.py`. It pairs classes by name, so a new resource needs no entry.

### Rule 4: imports point one way

Errors import nothing else from the package, and only `pinecone/grpc/` loads the Rust extension. `pinecone/_internal/` never imports a client or a resource, and models never import those or the HTTP client.

Sync and async code share only `_internal` and `models`. Only the root package imports from `pinecone` directly.

- **Why:** It prevents import cycles, and it keeps rule 2 true.
- **Copy this:** `pinecone/_internal/indexes_helpers.py`, which serves the sync and the async client.
- **Exceptions:** The `ROOT_IMPORTS` table in the test lists the modules that may import `__version__` from the root package.
- **Enforced by:** `test_import_layers.py` (contracts C1, C3, C5, C8, C9 and C10).

### Rule 5: one HTTP client and one JSON encoder send every request

Send every request through `HTTPClient` or `AsyncHTTPClient` in `pinecone/_internal/http_client.py`, with the body as `json=`. If you must encode a value yourself, call `_encode_json` from that module.

- **Why:** Retries, error mapping, timeouts, proxy settings and the check that refuses `NaN` live there. Code that goes around it loses them without a sign.
- **Copy this:** `self._http.post(...)` in `pinecone/client/backups.py`.
- **Enforced by:** `test_http_clients.py`, `test_import_layers.py` (contract C12), `test_request_encoding.py`, `test_no_orjson.py`, and the ruff import bans in `pyproject.toml`, which `test_banned_imports.py` keeps in force.

### Rule 6: the server decides which values are valid

Send an unknown region, mode, type or filter value as the caller wrote it. Don't check how long, large or many the values are either. When a response holds a value or a field this version does not know, decode the rest of it.

A fixed list or an upper limit is fine only for an option the SDK itself invented, or when HTTP, protobuf or JSON sets the limit.

- **Why:** A closed list or a copied limit breaks every installed version the day the server adds a value or raises the limit.
- **Copy this:** `BackupModel.status` in `pinecone/models/backups/model.py` is a plain `str`.
- **Enforced by:** `test_no_closed_value_lists.py` for requests, `test_open_response_fuzz.py` for responses, and `test_response_models.py` for the fields of every struct.
- **Not covered yet, for lists:** an `if x in LIST` that returns or has an `else` that raises, `get_args(...)`, `Enum(value)`, dict keys, and a list held in an attribute with a lowercase name.
- **Not covered yet, for limits:** a limit held in a lowercase name, an `if size <= MAX` with an `else` that raises, a limit wrapped in a call such as `int(MAX)`, `x not in range(...)`, and lower limits. The check does cover one lowercase name: a parameter whose default is a number or an UPPERCASE name.

### Rule 7: every SDK failure is a PineconeError

Raise a class from `pinecone/errors/exceptions.py`. A new public exception subclasses `PineconeError` and survives pickling.

- **Why:** `except PineconeError` is the documented way to catch everything, and process pools pickle exceptions.
- **Copy this:** `PineconeValueError`, which is also a `ValueError`, so older handlers keep working.
- **Enforced by:** `test_exception_classes.py`, `test_library_raises_pinecone_errors.py`. A new class also needs an example in `tests/unit/errors/exception_examples.py`, which is ordinary test data.

### Rule 8: calls are keyword-only, and data-plane requests take timeout=

A public method takes keyword arguments, except that one leading identifier, such as `name` or `id`, may be positional. The class carries `@keyword_only_methods`, so misuse names the parameters. A data-plane method that sends a request accepts `timeout=`.

- **Why:** Parameters can then be added or reordered without breaking callers, and a caller can bound any request.
- **Copy this:** `Documents` in `pinecone/client/documents.py`.
- **Exceptions:** The 9.x methods, `Inference.embed`, `Inference.rerank` and `upsert_from_dataframe` keep their positional order. The test lists them.
- **Enforced by:** `test_keyword_only_methods.py`, `test_data_plane_timeout.py`.

### Rule 9: old names forward to their replacement and do nothing else

A deprecated or legacy method calls its replacement and returns the result. It has no branches and builds no request. Current code never imports from a backwards-compatibility package.

- **Why:** Logic in a forward becomes a second implementation that drifts from the first.
- **Copy this:** `Pinecone.delete_index`, which is one call to `pc.indexes.delete`.
- **Exceptions:** The root package may name an old path in its lazy export table, and in the `TYPE_CHECKING` imports that mirror it.
- **Enforced by:** `test_flat_shim_no_translation_logic.py` and `test_import_layers.py` (contract C11).

### Rule 10: list() on a new resource returns a paginator over every item

On a new resource, `list()` returns `Paginator[Item]` (or `AsyncPaginator[Item]`) and walks every page. A separately named method returns one page.

- **Why:** A loop over a single page stops early and says nothing, so the caller loses data without an error.
- **Copy this:** `Assistants.list` and `Assistants.list_page` in `pinecone/client/assistants.py`.
- **Exceptions:** Ten older resources return one page, a full list object or an iterator of pages. A change would break callers, so they stay as they are. The test lists them, and new code must not copy them.
- **Enforced by:** `test_paginated_list.py`.

### Rule 11: import pinecone stays cheap

Export a name through `_LAZY_IMPORTS` in `pinecone/__init__.py`. Never import pandas, numpy, tqdm, multiprocessing or `pinecone._grpc` at module level. Declare every module that `pinecone/` imports eagerly as a runtime dependency.

- **Why:** It sets the start-up cost of every program that uses the SDK, and it lets the SDK install without the optional extras.
- **Copy this:** The `"Admin"` entry in `_LAZY_IMPORTS`, and `_na_singletons` in `pinecone/_internal/dataframe.py`, which imports pandas inside the function.
- **Enforced by:** `test_import_budget.py`, `test_module_level_import_ban.py`, `test_declared_dependencies.py`, `test_lazy_dir.py`, `test_lazy_models_exports.py`.

### Rule 12: responses are msgspec structs that share to_dict()

A response is a keyword-only `msgspec.Struct` with `StructDictMixin`, which gives it `to_dict()` and item access. If it has a field named `keys`, `values` or `items`, use `DictLikeStruct` instead, because `StructDictMixin` defines methods with those names.

Both are in `pinecone/models/_mixin.py`. Don't use pydantic or dataclasses for responses.

- **Why:** People expect every response to behave the same way.
- **Copy this:** `ListAssistantsResponse` in `pinecone/models/assistant/list.py`.
- **Enforced by:** `test_response_models.py`, and the ruff ban on pydantic, which `test_banned_imports.py` keeps in force.

### Rule 13: API versions, hosts and paths come from one place

Take API versions and Pinecone hosts from `pinecone/_internal/constants.py`. Add a URL scheme only through `normalize_host`. Percent-encode every value placed in a path.

- **Why:** A hard-coded host lets a test aimed at a simulator reach production. An unencoded `/` can address a different endpoint.
- **Copy this:** `quote(name, safe='')` in `pinecone/client/indexes.py`.
- **Enforced by:** `test_hosts_and_schemes.py`, `test_api_version_literals.py`, `test_path_param_encoding_scan.py`.

### Rule 14: waiting uses the shared helper

To wait for an index to be ready, call `poll_index_until_ready` or `async_poll_index_until_ready`. For any other wait, write a loop only if it computes each sleep with `poll_sleep_seconds` and checks the limit with `validate_wait_timeout`. All four are in `pinecone/_internal/indexes_helpers.py`.

- **Why:** Hand-written loops have accepted negative timeouts, slept past the deadline and missed a failed state.
- **Copy this:** `Indexes.delete` in `pinecone/client/indexes.py`, which waits for an index to be gone.
- **Enforced by:** `test_wait_loops.py`.
- **Not covered yet:** No check finds a wait that skips `validate_wait_timeout`.

### Rule 15: unit tests are sealed, and every API operation has a conformance test

A unit test never reads a `PINECONE_*` variable or reaches the network. Each operation in the API spec has a test in `tests/unit/conformance/` that claims it with `@api_op`.

- **Why:** A test that depends on a live service or a local key fails for the wrong reason.
- **Copy this:** `tests/unit/conformance/test_db_control_backups_2026_07.py`.
- **Enforced by:** `tests/unit/conftest.py`, which refuses network access in every unit test, and `test_conformance_claims.py`.
- **Not covered yet:** A new API operation is seen only after `scripts/api_coverage.py --write-manifest` has run.

## Supporting rules

### Rule S1: every internal helper has a caller

A helper in `pinecone/_internal/` has a caller outside its own tests.

- **Why:** Unused code still has to be read and maintained.
- **Copy this:** `poll_sleep_seconds` in `pinecone/_internal/indexes_helpers.py`, which `Indexes.delete` calls.
- **Enforced by:** `test_orphaned_helpers.py`.

### Rule S2: public type hints resolve at runtime

`typing.get_type_hints()` works on the public schema builder and documents methods.

- **Why:** Tools that read annotations at runtime, such as agent frameworks, break when a name can't be found.
- **Copy this:** `pinecone/schema_builder.py`, which imports `FieldEmbedConfig` at module level because `add_string_field` names it in a type hint.
- **Enforced by:** `test_public_type_hints_resolve.py`.

### Rule S3: every check in this directory explains its failure

Every test module here declares its rule, and every failure prints the shared message. Every exemption has a reason and still applies.

- **Why:** A reader who sees an ordinary assertion error may edit the test instead of the code.
- **Copy this:** `test_no_orjson.py`, which declares `RULE` and reports through `enforce()`.
- **Enforced by:** `test_failure_messages.py`, `test_exemptions.py`.
