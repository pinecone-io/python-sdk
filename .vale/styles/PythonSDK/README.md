# PythonSDK Vale style

Rules this repository adds on top of the shared `SDKProse`, `SDKDocs` and
`SDKPullRequest` styles from
[pinecone-io/sdk-styleguide](https://github.com/pinecone-io/sdk-styleguide).
The shared styles are pinned by commit in the `Packages` line of `.vale.ini`
and the `.vale/*.ini` files; `vale sync` downloads them into `.vale/styles/`,
which is gitignored. Each shared style's README lists its rules.

| Rule | Level | Why | Flags |
| --- | --- | --- | --- |
| `PrivateRepo` | warning | Docs readers can't see Pinecone's private repositories, so naming one explains nothing. Off for PR descriptions. | `pinecone-db` |
| `HeadingCase` | warning | `SDKProse.HeadingCase` with one more exception, `Evidence`, because the PR format check (`.github/workflows/pr-format.yml`) requires a `## Testing / Evidence` section. PR descriptions only; `.vale/pr-description.ini` turns `SDKProse.HeadingCase` off in its favor. Keep its other exceptions in step with the shared rule when bumping the SHA. | Title Case headings |

To bump the shared styles, change the SHA in every `Packages` line, run
`vale sync`, and lint the docs and docstrings.
