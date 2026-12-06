# Pinecone Vale style

Prose rules for Pinecone SDK documentation: guides, READMEs and doc comments.
Nothing in this directory is specific to one SDK or language, so any SDK repo
can use it as is. Repo-specific settings (which files to lint, per-path
exceptions, how doc comments are extracted) belong in that repo's `.vale.ini`.

Each rule is one YAML file. `extends` picks the check type, `tokens` (or
`swap`) lists the regular expressions it matches, `message` is what the reader
sees (`%s` is the matched text), and `level` is `error`, `warning` or
`suggestion`. Vale skips code spans and code blocks.

Only `error` fails CI. A rule is `error` only when it has close to zero false
positives; the rest are `warning` (shown in CI, never failing) or `suggestion`
(shown only when you ask for them).

## Rules

Rule 10 of the SDK lint rules proposal: user docs say what the SDK does, not
what the server does today.

| Rule | Level | Why | Flags |
| --- | --- | --- | --- |
| `ServerLimits` | error | Server limits change; a quoted number goes stale and invites support requests. Name the constraint and the error instead. | `2 MB`, `96 records per request`, `100 requests per second`, `takes about a second` |
| `StatusNumber` | warning | Callers catch exception classes, not status numbers. | `HTTP 403`, `returns a 404`, `429 Too Many Requests` |
| `Backend` | warning | Server components, server bugs and spec tooling aren't part of the caller's contract. | `backend`, `gateway`, `pinecone-db`, `known bug`, `feature flag`, `additionalProperties` |
| `TimeBound` | warning | Wording anchored to a moment in time (the server's current state, a recent change, a promise about later) goes stale without anyone noticing. Repos usually turn it off for migration guides, which describe changes between versions. | `currently`, `not yet supported`, `will be fixed`, `soon` (not `as soon as`), `upcoming`, `recently`, `today`, `going forward`, `is now`, `now raises`, `no longer accepts`, `previously`, `prior to version`, `earlier releases`, `the old behavior`, `used to return` |
| `Speculation` | warning | Docs state what the SDK does; guesses about server state can't be acted on. | `probably`, `presumably`, `we think`, `it seems` |

From the house doc-comment and writing guides:

| Rule | Level | Why | Flags |
| --- | --- | --- | --- |
| `DevHistory` | error | Describe the current state, or the change since the last release, never the branch's history. | `re-added as`, `was reintroduced`, `was removed and now` |
| `ApiVersionDate` | warning | Callers pick an SDK version, not an API date. API dates belong in migration guides. | `2026-10` |
| `CurlyQuotes` | error | Curly quotes break copy and paste into code. | `“`, `”`, `‘`, `’` |
| `Filler` | suggestion | Conversational and filler phrases a reader never needs in reference docs. (`in order to` lives in `PlainWords`.) | `Please note that`, `This method`, `let us know if`, `feel free to`, `reach out`, `simply`, `basically`, `as mentioned above`, `it should be noted` |
| `PlainWords` | suggestion | A plainer word says the same thing. | `utilize` → `use`, `in order to` → `to` |
| `AIVocabulary` | suggestion | Words that read as machine-written. | `crucial`, `seamless`, `delve`, `showcase` |
| `EmDash` | suggestion | Em dashes are a machine-writing tell; a period or comma reads better. | `—` |

For skimmable prose. Human reviewers read docs in short passes, and a wall of
text hides the one sentence they need.

| Rule | Level | Why | Flags |
| --- | --- | --- | --- |
| `ParagraphLength` | warning | More than three sentences in a paragraph is hard to skim. Split it, or turn parallel points into bullets. Lists, tables and code don't count. | A four-sentence paragraph |
| `SentenceLength` | warning | A sentence over 35 words makes the reader hold too much at once. Split it. | A 36-word sentence |

`extends: occurrence` counts how often `token` matches inside one `scope`
(`paragraph` or `sentence`) and alerts when the count passes `max`. The
`ParagraphLength` token treats `e.g.`, `i.e.` and `etc.` as part of the
sentence rather than as an ending.

## Turning a rule off

In Markdown, around the passage:

```markdown
<!-- vale Pinecone.ServerLimits = NO -->
The client splits uploads into 4 MB chunks.
<!-- vale Pinecone.ServerLimits = YES -->
```

In reStructuredText: `.. vale Pinecone.ServerLimits = NO` and `= YES`.

To turn a rule off for a whole file or folder, add a section to the repo's
`.vale.ini`:

```ini
[docs/migration/*.md]
Pinecone.ApiVersionDate = NO
```

Each repo decides how doc comments opt out. The Python SDK uses a
`# docs-lint: allow ServerLimits` comment on or above the `def`/`class` line.
