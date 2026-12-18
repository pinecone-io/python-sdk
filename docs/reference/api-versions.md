# API versions by SDK release

Each SDK release sends one Pinecone API version in the `X-Pinecone-Api-Version`
header, and its request and response models match that version. Upgrading the SDK
is how you move to a newer API version.

Some values name an API version, such as `minimum_api_version` on an
[incompatible resource](../migration/incompatible-resources.md) or in
`ApiError.details`. To act on one, find the earliest release in the table below whose
API version is that date or later, and upgrade to that release or a later one. For
example, a `minimum_api_version` of `2026-10` needs pinecone 11.0.0 or later.

| First release | Released | API version sent |
| --- | --- | --- |
| 11.0.0 | 2026-12-11 | `2026-10` |
| 10.0.0 | 2026-09-03 | `2026-07` |
| 9.0.0 | 2026-05-04 | `2025-10` (see note) |
| 8.0.0 | 2025-11-18 | `2025-10`, over REST and gRPC |
| 7.0.0 | 2025-05-20 | `2025-04` |
| 6.0.0 | 2025-02-07 | `2025-01` |
| 5.3.0 | 2024-09-18 | `2024-07` on the control and data planes; bulk import sends `2024-10` |
| 5.0.0 | 2024-07-31 | `2024-07` on the control plane only |

Each row holds until the next one: for example, every 10.x release sends `2026-07`.
Releases before 5.0.0 send no API version header from the core client.

Note: 9.x sends `2026-04` for a few Assistant calls. These are `upload_file` with a
`file_id`, and, from 9.0.1, listing files and listing assistants by page.
