# Contributing

- **Design rules:** [`tests/unit/architecture/README.md`](tests/unit/architecture/README.md) lists the rules new code follows, such as where a new operation goes, with an example of each to copy. The `Architecture` CI check enforces them. If it fails, change your code, not the test.
  - Adding a top-level method to a client means adding its name to `index_client_methods.txt` or `pinecone_client_methods.txt` in that directory. That needs human code-owner approval, and agents must not add names on their own.
- **No code comments:** CI fails on any comment in a Python file that is not a tool directive such as `# noqa` or `# type: ignore[...]`; carry the meaning in a name, a type or a docstring instead.
  - Run `python3 scripts/check_comments.py` to check locally. Its docstring lists the allowed directives.
  - Its `PENDING` tuple names the paths that still hold comments. Remove a path from it once you clean that path.
- **Prose lint:** CI runs Vale over `docs/`, `README.md` and public docstrings. To run it locally, see "Prose lint (Vale)" in `docs/README.md`.
  - Vale also runs on each PR description, which must be bullets rather than long paragraphs, with short headings and table cells.
  - The rules are the `SDKProse` and `SDKPullRequest` styles from [pinecone-io/sdk-styleguide](https://github.com/pinecone-io/sdk-styleguide). Run `vale sync` once to download them.
