# Contributing

- **Design rules:** [`tests/unit/architecture/README.md`](tests/unit/architecture/README.md) lists the rules new code follows, such as where a new operation goes, with an example of each to copy. The `Architecture` CI check enforces them, and the README says what it does not cover yet. Follow those parts too. If the check fails, change your code, not the test.
- **No code comments:** CI fails on any comment in a Python file that is not a tool directive such as `# noqa` or `# type: ignore[...]`; carry the meaning in a name, a type or a docstring instead.
  - Run `python3 scripts/check_comments.py` to check locally. Its docstring lists the allowed directives.
  - Its `PENDING` tuple names the paths that still hold comments. Remove a path from it once you clean that path.
- **Prose lint:** CI runs Vale over `docs/`, `README.md` and public docstrings. To run it locally, see "Prose lint (Vale)" in `docs/README.md`.
  - Vale also runs on each PR description, which must be bullets rather than long paragraphs, with short headings and table cells.
  - The rules are the `SDKProse` and `SDKPullRequest` styles from [pinecone-io/sdk-styleguide](https://github.com/pinecone-io/sdk-styleguide). Run `vale sync` once to download them.
