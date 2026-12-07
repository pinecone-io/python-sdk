# PRDescription Vale style

Rules for pull request descriptions. Reviewers skim a description, so it
should be bullets, not walls of text. `.github/workflows/pr-prose.yml` runs
these rules on every PR's description, with `.vale/pr-description.ini` as the
config.

- Only `error` fails the check. `warning` shows in the log and never fails.
- Code and blockquotes are skipped, including code inside a table cell.
  Blockquotes hold quoted text and bot summaries (Cursor Bugbot appends one)
  that the author didn't write.
- The config also turns on `Pinecone.SentenceLength` and
  `Pinecone.ParagraphLength` from the docs style, as earlier warnings.

## Rules

| Rule | Level | Flags |
| --- | --- | --- |
| `ParagraphLength` | error | A paragraph of more than 4 sentences |
| `ParagraphWords` | error | A paragraph of more than 100 words |
| `SentenceLength` | error | A sentence of more than 50 words |
| `BulletLength` | error | A bullet of more than 100 words, not counting nested bullets |
| `BulletSentences` | warning | A bullet of more than 3 sentences |
| `InlineList` | warning | A sentence with 3 or more semicolons, which is a list written as prose |
| `HeadingLength` | error | A heading of more than 8 words |
| `HeadingPunctuation` | error | A heading that ends in `.`, `:`, `;`, `!` or `,` (a question mark is fine) |
| `HeadingCase` | warning | A heading not in sentence case, such as `What Changed`. `Testing / Evidence` is allowed, since the PR format check requires it |
| `CellWords` | error | A table cell of more than 40 words |
| `CellSentences` | error | A table cell of more than 2 sentences |
| `CellLength` | warning | A table cell of more than 30 words |

The limits come from the descriptions of the 100 PRs before this style was
added (#903 to #1002):

- 83 pass and 17 fail.
- Every failure has prose that reads better as bullets, or a paragraph inside
  a table cell.
- No heading in those PRs is over 6 words or ends in punctuation.

## Running it locally

```bash
gh pr view <number> --json body -q .body > /tmp/pr-description.md
vale --config .vale/pr-description.ini /tmp/pr-description.md
```

`tests/unit/tooling/test_pr_description_lint.py` checks each error rule at
its limit, and runs the rules on the fixtures in
`tests/unit/tooling/pr_descriptions/`.
