# Pinecone SDK docs

Sphinx sources for the published SDK reference. This file is in `conf.py`'s
`exclude_patterns`, so it never renders — it's notes for whoever builds the docs.

## Building

Every target runs from this directory, and `uv` is the only supported runner
(there is no poetry setup here). The Makefile wraps `uv run --extra docs
sphinx-build`, so the `docs` extra installs itself on first use:

```bash
cd docs
make html
```

Output lands in `docs/_build/html/index.html`.

Other targets:

| Target | What it does |
| --- | --- |
| `make html` | Full HTML build |
| `make doctest` | Runs the doctests in `pinecone/` docstrings |
| `make coverage` | Reports undocumented objects |
| `make clean` | Removes `_build/` |

## Warnings are errors

`SPHINXOPTS` defaults to `-W` (`--fail-on-warning`), so any warning fails the
build. CI runs the same flag, which means a warning caught locally is a warning
that would have blocked the merge. It reports every warning before failing, so
one run gives you the whole list.

To iterate without the gate, override it: `make html SPHINXOPTS=""`.

If the `--extra docs` resolution is slow or you've already synced the
environment, skip it the way CI does:

```bash
make html SPHINXBUILD="uv run --no-sync sphinx-build"
```

## Raw markup on the page

Some mistakes build without a warning and show readers the markup itself. The
common one is code or a role inside bold text, which reStructuredText can't
nest. After a build, check the HTML for them from the repo root:

```bash
uv run --no-sync python scripts/check_docs_rules.py
```

Each report gives the page and anchor, the text and the fix. It also names the
source file, with the line number, when the script can find them.

To add a rule, add a `Rule` to `RULES` in that script. Its `planted` field is a
defect the rule must catch, and `--self-test` fails if the rule misses it.

## Doctests

`make doctest` executes the `>>>` examples in the docstrings under `pinecone/`.
Nothing in `docs/**.md` or `docs/**.rst` is executed, so prose-guide snippets are
not covered by it. `conf.py`'s `doctest_global_setup` mocks the HTTP layer and
pre-binds `pc` and `admin`, which is why the examples can make API calls without
credentials.

`autodoc_mock_imports` covers `pinecone._grpc` and `pandas`, so the gRPC client
and the DataFrame helpers are stubs during a build. Examples that need either
one for real won't run under doctest.

## PR previews

Each same-repo PR gets a rendered copy of its docs. After CI's "Sphinx docs
build" job passes, `.github/workflows/docs-preview.yml` deploys the HTML to the
`gh-pages` branch under `pr-preview/pr-<N>/` and posts the URL as a sticky PR
comment. Closing the PR removes the folder.

The Pages site is private, so only people with read access to the repo can open
it. Fork and Dependabot PRs get no preview.

If the deploy fails, download the `docs-html` artifact from the CI run's
summary page instead (kept 7 days).

## Cross-reference checking

`nitpicky` is off in `conf.py`, so an unresolved cross-reference does not fail the
`-W` build. Check them with:

```bash
uv run --no-sync sphinx-build -E -n -b html . _build/nit -q
```

`conf.py` resolves most targets for you:

- `msgspec`, `pandas` and the Python stdlib link through intersphinx.
- A bare name such as `NotFoundError` or a `pinecone.X` alias links to the one
  documented object it names.
- A name two documented objects share stays unresolved. Qualify it, for example
  `` :class:`~pinecone.models.enums.EmbedModel` ``.
- Private and internal targets (any `_`-prefixed segment, the HTTP clients, type
  variables) are ignored.

A public name never goes in `nitpick_ignore`; give it a reference entry instead.
Once the remaining docstring warnings are fixed, set `nitpicky = True` so CI
enforces this.

## Prose lint (Vale)

CI runs [Vale](https://vale.sh) over these docs, the top-level `README.md` and
the public docstrings in `pinecone/`. Most rules are the shared `SDKProse` and
`SDKDocs` styles from
[pinecone-io/sdk-styleguide](https://github.com/pinecone-io/sdk-styleguide),
pinned by commit in `.vale.ini`; each style's README there says why each rule
exists.

Rules only this repo needs are in `.vale/styles/PythonSDK/README.md`. Only
error-level alerts fail the build; warnings show in the log.

Install Vale once (`brew install vale`, or a release binary from
https://github.com/vale-cli/vale/releases), then from the repo root:

```bash
vale sync                                     # download the pinned shared styles
vale --minAlertLevel=warning README.md docs   # errors and warnings
vale --minAlertLevel=suggestion docs          # everything
python scripts/lint_docstrings.py             # public docstrings in pinecone/
```

`lint_docstrings.py` copies each public docstring into a temporary `.rst` file,
runs Vale on it and reports alerts at the docstring's `file:line`. To exempt one
docstring from a rule, put `# docs-lint: allow ServerLimits` on or directly above
its `def` or `class` line. In Markdown, wrap the passage in
`<!-- vale SDKDocs.ServerLimits = NO -->` and `<!-- vale SDKDocs.ServerLimits = YES -->`.
