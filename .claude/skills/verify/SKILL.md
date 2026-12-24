---
name: verify
description: Prove a change to the Pinecone Python SDK with the local equivalents of its CI gates, cheapest first - the architecture tests, ruff, mypy --strict, the uv lock check, targeted unit tests, Vale, docstring doctests, the Sphinx docs build, the full unit suite, and, when the change calls for them, the Rust checks and a wheel-only install check. Use before claiming a change works, passes, is fixed, is done, or is ready for review or a PR; before committing or pushing; and when asked to run the tests, run CI locally, check a change, lint, or typecheck. Does not cover integration, smoke, or live-service tests.
---

# Verify a change

Run every command from the repo root and stop at the first failure your change caused. The one known exception is offline network noise in the docs build (step 4).

Report what you ran and what passed. If you skipped a step, say so and give the reason.

## Ground rules

- Never call the production Pinecone API. In the shell you verify from, unset `PINECONE_API_KEY`, `PINECONE_CLIENT_ID` and `PINECONE_CLIENT_SECRET`, and `export PINECONE_SDK_ENV_FILE=/dev/null`. Without that export, `tests/live_suite.py` loads a `.env` from this tree or from the main checkout.
- Always give pytest a path (`tests/unit`). A bare `pytest` also collects `tests/integration` and `tests/smoke`, which use a real API key and are out of scope. `tests/perf` is mocked and runs offline (`uv run --no-sync pytest tests/perf -q`). It is optional, for changes to gRPC dispatch.
- A dead proxy (`HTTPS_PROXY=http://127.0.0.1:9`) catches only stray plain `httpx` or `requests` calls. The SDK builds its own transport with an explicit proxy setting, and the Rust gRPC channel ignores the variable. The mocks in the tests are the real protection.
- Network use: `uv sync`, a cold-cache `uv lock --check`, `uv build`, and cargo with a cold `~/.cargo` read package registries. The docs build fetches public intersphinx inventories. `tests/unit/tooling/test_package_metadata.py` runs `uv tool run maturin`, which needs PyPI unless `UV_OFFLINE=1` is set and uv's cache is warm.
- Don't make a guard test pass by editing the test. If anything in `tests/unit/architecture/` fails, change the design of your code. Don't edit a file in that directory, including its exemption lists and `.txt` files, unless the task explicitly asks for a change to a design rule. Deleting an exemption that no longer applies is right. If it is listed in a file under `tests/unit/architecture/`, the pull request then needs a maintainer to add the `architecture-change` label. The `.txt` allowlists also need human code-owner approval, and agents must not add names on their own. The same goes for `tests/unit/conformance/divergences_2026-10.json`. If you see no way to satisfy a rule, stop and ask.

## Setup (once per checkout, and after any dependency or `rust/` change)

```bash
uv sync --group dev --extra docs --reinstall-package pinecone
```

`--reinstall-package pinecone` rebuilds the Rust extension. A plain `uv sync` does not rebuild it after a change under `rust/`, and a reused worktree can carry an old build. A stale build shows up as gRPC test failures such as `'builtins.GrpcChannel' object has no attribute ...`, or as extra skips.

The build needs `protoc` and a Rust toolchain. CI pins protoc 28.3 and Rust 1.98.0. Every later step runs with `--no-sync`, so it never re-syncs.

To list your changed files, for scoping the steps below:

```bash
BASE=$(gh pr view --json baseRefName -q .baseRefName 2>/dev/null || echo main)
git diff --name-only --diff-filter=d "origin/$BASE"...HEAD
```

## 1. Design rules (CI job `Architecture`)

```bash
uv run --no-sync pytest tests/unit/architecture -q -rN
```

- Run this before any other test. It takes about 15 seconds.
- A failure means the change breaks a design rule of the SDK, not that a feature misbehaves. The message names the rule and what to change.
- Stop there and change the design of your code. Nothing else is worth testing until these pass, because the code under test is going to change.
- `tests/unit/architecture/README.md` lists every rule with an example to copy.
- CI runs them on Python 3.10 and 3.15. Locally, one Python is enough.

## 2. Static gates (CI jobs `lint`, `typecheck`)

```bash
uv run --no-sync ruff check                 # add file paths to scope; `--fix` to apply fixes
uv run --no-sync ruff format --check        # add file paths to scope; drop --check to apply
uv run --no-sync mypy --strict pinecone/ tests/
uv lock --check
uv run --no-sync python scripts/generate_init_stub.py --check   # prints nothing when in sync
uv run --no-sync python scripts/check_comments.py               # prints nothing when clean
```

- To iterate, run mypy on just the touched files. Run the full command before you claim success; it takes seconds with a warm cache.
- If the stub check fails, run `uv run --no-sync python scripts/generate_init_stub.py` and commit `pinecone/__init__.pyi`. Fix lock drift with `uv lock`.
- The comment check fails on any comment in a Python file and prints each one as `path:line:col`. The module docstring of `scripts/check_comments.py` lists the tool directives it allows. Delete the comment, or carry its meaning in a name or a docstring.

## 3. Targeted unit tests

```bash
uv run --no-sync pytest tests/unit/test_index_upsert_batching.py -q   # by file
uv run --no-sync pytest tests/unit -k batch -q                         # by keyword
grep -rl '<module or symbol>' tests/unit                               # find the tests for your code
```

Test file names often don't say what they cover, so search by symbol. Some `docs/` pages are executed by unit tests. After editing one, run the tests from `grep -rl '<page>.md' tests/unit`.

## 4. Docs and examples (CI jobs `prose-lint`, `docs`)

Run these when you changed docstrings, `docs/`, `README.md`, or public API names.

```bash
vale sync                                       # once: download the pinned shared styles
vale --minAlertLevel=warning README.md docs     # scope: list the changed .md/.rst files
python3 scripts/lint_docstrings.py              # scope: list the changed pinecone/*.py files
make -C docs doctest SPHINXBUILD="uv run --no-sync sphinx-build"
make -C docs html SPHINXOPTS="-W -E" SPHINXBUILD="uv run --no-sync sphinx-build" > /tmp/docs.log 2>&1; rc=$?
bad=$(grep -E 'WARNING|ERROR|CRITICAL|Traceback|Exception' /tmp/docs.log | grep -v -e 'failed to reach any of the inventories' -e "unknown keyword: 'await'")
if [ $rc -eq 0 ] || { [ -z "$bad" ] && grep -q '^build finished with problems' /tmp/docs.log; }; then echo "docs: ok"; else echo "docs: FAIL (rc=$rc)"; echo "$bad"; tail -3 /tmp/docs.log; fi
uv run --no-sync python scripts/check_docs_urls.py
uv run --no-sync python scripts/check_redirect_anchors.py
uv run --no-sync python scripts/check_docs_rules.py --self-test && uv run --no-sync python scripts/check_docs_rules.py
```

- Vale must be on PATH (`brew install vale`). CI pins Vale 3.30.0. Only error-level alerts fail. To exempt a passage from a rule, see "Prose lint (Vale)" in `docs/README.md`.
- `make doctest` runs the `>>>` examples in `pinecone/` docstrings, with HTTP mocked by `docs/conf.py`. CI does not run it, so run it whenever you add or change a `>>>` example. It must report `0 failures`.
- The HTML build treats warnings as errors, and `-E` forces a full rebuild, as CI does. Offline, it exits non-zero because of unreachable intersphinx inventories and the `await` reference that depends on them. The `if` line passes such a build only when Sphinx finished and printed no warning, error or traceback outside those two messages. It must print `docs: ok`. Anything else is a real failure, including a build that never reached Sphinx. The HTML is still written, so the checks after it still run.
- CI's docs job installs only the `docs` extra, so a build that depends on a dev-only package passes locally and fails in CI.

## 5. Full unit suite (CI job `unit-tests`)

```bash
uv run --no-sync pytest tests/unit --ignore=tests/unit/architecture -q -rfEs -p no:cacheprovider > /tmp/unit.log 2>&1; echo "rc=$?"
tail -15 /tmp/unit.log
```

- This skips `tests/unit/architecture`, as CI does. If any file changed after step 1 passed, run step 1 again before you report a pass. That includes changes from `ruff check --fix`, `ruff format`, and a regenerated stub.
- The suite takes 2-3 minutes. Raise the command timeout (for example to 600000 ms) or run it in the background. Judge the `rc`; a pipe into `tail` would hide it.
- To finish sooner, add `-n 6` (pytest-xdist). If workers report different test collections, a parametrize id is not deterministic: give that parameter an explicit id.
- Pass means `rc=0`, no failures or errors, and only these skips: `tqdm` not installed (`test_batching.py`), `TCP_KEEPIDLE` on non-Linux (`test_socket_options.py`), and the missing API spec checkout (`tooling/test_api_coverage.py`). Any other skip, especially an `importorskip("pinecone._grpc")`, means the extension is missing or stale, so rerun setup.
- CI runs Python 3.10-3.15 with `-v --cov --cov-report=term-missing --durations=25`. Locally, one Python is enough. Don't add `--python` to a `--no-sync` run: uv warns and runs the venv's Python anyway.

## 6. When the change calls for them

**Rust** (CI job `rust`), when `rust/`, `Cargo.toml` or `Cargo.lock` changed. Add `+1.98.0` after each `cargo` when that toolchain is installed, since clippy lints differ by version:

```bash
( cd rust && cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo check --all-targets && cargo test --no-default-features )
```

**Wheel-only install** (CI job `wheel-install-verify`), when `[project].dependencies`, a third-party import in `pinecone/`, or `_LAZY_IMPORTS` changed. It catches a runtime dependency that only the dev group was providing:

```bash
W=$(mktemp -d) && uv build -q --wheel --out-dir "$W" && uv venv -q -p 3.12 "$W/venv" \
  && uv pip install -q --python "$W/venv/bin/python" "$W"/*.whl \
  && ( cd "$W" && "$W/venv/bin/python" -c "import pinecone, pinecone._grpc; [getattr(pinecone, n) for n in pinecone._LAZY_IMPORTS]; print('ok')" )
```

It runs from outside the repo so the source `pinecone/` can't shadow the installed wheel.
