# Resources this API version can't describe

A project can hold resources created with features that only a newer API
version knows about: an index whose schema uses a newer field type, or a
backup of such an index. API version 2026-10 can't describe them, so list
responses leave them out. This SDK reports them separately:

- every list result has an `incompatible` attribute holding the resources that
  were left out, as an empty list when there are none;
- the first list response that leaves something out emits an
  `IncompatibleResourceWarning`, once per resource type per process;
- describing or changing such a resource raises `FailedPreconditionError`
  with reason `RESOURCE_INCOMPATIBLE_WITH_API_VERSION`. Deleting it still
  works;
- opening such an index by name, `pc.index(name=...)`, raises the same error,
  because the SDK looks up the host through describe and the list entry has
  no host. The data plane still serves the index, so open it with
  `pc.index(host=...)`, taking the host from the Pinecone console. Opening by
  host is good practice anyway, because it skips the describe round trip.

Listing never raises because of these resources. Code that walks a list to
act on every resource, such as a bulk delete, should check `.incompatible`,
or it will report success while resources remain.

The snippets run in order against one client:

```python
from pinecone import Pinecone

pc = Pinecone(api_key="your-api-key")
```

## Contents

- [Which lists carry `incompatible`](#incompatible-which-lists)
- [The warning](#incompatible-warning)
- [Silencing the warning or making it an error](#incompatible-filters)
- [Iterating and bulk deletes](#incompatible-bulk-delete)
- [Async](#incompatible-async)
- [Fetching only the incompatible entries](#incompatible-list-incompatible)

(incompatible-which-lists)=
## Which lists carry `incompatible`

| Call | Entry type | Identifier |
| --- | --- | --- |
| `pc.indexes.list()`, `pc.list_indexes()` | `IncompatibleIndex` | `name` |
| `pc.collections.list()` | `IncompatibleCollection` | `name` |
| `pc.backups.list()`, `pc.indexes.list_backups()` | `IncompatibleBackup` | `backup_id` |
| `pc.restore_jobs.list()` | `IncompatibleRestoreJob` | `restore_job_id` |
| `pc.backup_schedules.list()`, `pc.backup_schedules.iter_schedules()` | `IncompatibleBackupSchedule` | `schedule_id` |
| `pc.backup_schedules.history()`, `pc.backup_schedules.iter_history()` | `IncompatibleBackup` | `backup_id` |

Every entry also has `resource_id`, which reads the identifier whatever the
type calls it. It also has the fields the server sends: `message` and two API
versions.

- `minimum_api_version` is the earliest generally available API version that can
  describe it, or `None`.
- `preview_api_version` is the earliest early-access version, or `None`.

When both versions are `None`, no public API version can describe
the resource yet.

For a call that returns a paginator, such as `pc.indexes.list()`, the
paginator's `incompatible` fills in as you iterate and covers every page read
so far:

```python
indexes = pc.indexes.list()
names = [index.name for index in indexes]
print(names)                                              # ['movies']
print([entry.name for entry in indexes.incompatible])     # ['docs-v2']
print(indexes.incompatible[0].minimum_api_version)        # 2027-04
```

A paged result such as `pc.backups.list()` carries the entries from its own
response:

```python
page = pc.backups.list()
print([entry.backup_id for entry in page.incompatible])   # ['bk-2027']
```

Printed results show the count, and notebooks and IPython show the names too:

```python
print(page)   # BackupList([...], +1 incompatible)
```

(incompatible-warning)=
## The warning

The first list response that leaves out resources of a type emits one
`IncompatibleResourceWarning`, a subclass of `UserWarning`, pointing at your
line. The text is fixed for each resource type and does not include a count:

```text
IncompatibleResourceWarning: Some indexes in this project use features that
API version 2026-10 can't represent, so they are not included in list results. The
result's .incompatible attribute names them and the API versions that can
describe them. Upgrade the Pinecone SDK to work with those that name a
`minimum_api_version`.
```

Indexes, collections, backups, restore jobs and backup schedules each warn
once. Schedule history counts as backups. Changing the warning filters lets
each one show again, as with Python's own once-only warnings, so a filter you
add later takes effect.

(incompatible-filters)=
## Silencing the warning or making it an error

The standard `warnings` filters control it. To silence it, after checking
`.incompatible` yourself:

```python
import warnings

from pinecone import IncompatibleResourceWarning

warnings.simplefilter("ignore", IncompatibleResourceWarning)
```

To make it an error, so that a script stops instead of acting on a partial
list:

```python
warnings.simplefilter("error", IncompatibleResourceWarning)

pc.collections.list()
# IncompatibleResourceWarning: Some collections in this project
```

With the `"error"` filter, every list call whose response leaves something out
raises, not only the first. In a pytest suite, the filter
`error::pinecone.IncompatibleResourceWarning` (in `filterwarnings` or after
`-W`) does the same. Python's own `-W` option and `PYTHONWARNINGS` can't name
it, because they are read before `pinecone` is imported.

The rest of this page silences it:

```python
warnings.simplefilter("ignore", IncompatibleResourceWarning)
```

(incompatible-bulk-delete)=
## Iterating and bulk deletes

A loop over a list acts only on the resources this API version can describe.
Check `.incompatible` after the loop and report what is left.

`pc.backups.list()` returns one page, and its `incompatible` covers only that
page. To act on every backup, follow `pagination.next` until it is `None`,
collecting the backups and the incompatible entries from every page. Finish
listing before you delete: deleting while paging shifts the pages still to
come.

```python
backup_ids: list[str] = []
incompatible: list[str] = []
token = None
while True:
    page = pc.backups.list(pagination_token=token)
    backup_ids += [backup.backup_id for backup in page]
    incompatible += [entry.backup_id for entry in page.incompatible]
    token = page.pagination.next if page.pagination else None
    if token is None:
        break

for backup_id in backup_ids:
    pc.backups.delete(backup_id=backup_id)

print(incompatible)                                       # ['bk-2027', 'bk-2028']
```

Deleting an incompatible resource by its identifier works, so a cleanup
script can remove them too:

```python
for backup_id in incompatible:
    pc.backups.delete(backup_id=backup_id)
```

A paginator, such as the one `pc.indexes.list()` returns, follows the pages
for you, and its `incompatible` collects the entries from every page it has
read. Read it after the loop, since it fills in as pages arrive:

```python
indexes = pc.indexes.list()
for index in indexes:
    pc.indexes.delete(index.name, timeout=-1)

for entry in indexes.incompatible:
    pc.indexes.delete(entry.name, timeout=-1)
```

Describing one raises:

```python
pc.indexes.describe("docs-v2")
# FailedPreconditionError: [412 FAILED_PRECONDITION] Index docs-v2 uses features
```

(incompatible-async)=
## Async

`AsyncPinecone` returns the same results, with the same `incompatible`
attribute and the same warning:

```python
import asyncio

from pinecone import AsyncPinecone


async def delete_all() -> list[str]:
    async with AsyncPinecone(api_key="your-api-key") as apc:
        backup_ids: list[str] = []
        left: list[str] = []
        token = None
        while True:
            page = await apc.backups.list(pagination_token=token)
            backup_ids += [backup.backup_id for backup in page]
            left += [entry.backup_id for entry in page.incompatible]
            token = page.pagination.next if page.pagination else None
            if token is None:
                break
        for backup_id in backup_ids:
            await apc.backups.delete(backup_id=backup_id)

        indexes = apc.indexes.list()
        async for index in indexes:
            await apc.indexes.delete(index.name, timeout=-1)
        left += [entry.name for entry in indexes.incompatible]
        return left


print(asyncio.run(delete_all()))           # ['bk-2027', 'bk-2028', 'docs-v2']
```

(incompatible-list-incompatible)=
## Fetching only the incompatible entries

`pc.indexes.list_incompatible()` and `pc.collections.list_incompatible()`
return only the entries, as a plain list, and do not warn. Use them to check
for incompatible resources without listing the rest:

```python
entries = pc.indexes.list_incompatible()
print([(entry.name, entry.minimum_api_version) for entry in entries])   # [('docs-v2', '2027-04')]
```
