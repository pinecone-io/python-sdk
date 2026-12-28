# Releasing

One workflow publishes every final release of `pinecone` to PyPI:
`.github/workflows/release-prod.yaml`, run from `main` of
`pinecone-io/python-sdk`. It releases one commit of one release line at a time.

The lines, and everything that differs between them, are in
`.github/release-lines.toml`, which `scripts/release/lines.py` reads.

A release line is one major version that still gets releases, such as 10.x. The
current line is released from `main`; every other line has its own branch,
such as `release-10.x`.

Development happens in the internal repository, and
`scripts/sync_to_public.sh` mirrors it to the public one. Releases run in the
public repository, where the PyPI trusted publisher and the docs deploy key are.

## What you need

- Write access to both repositories, to merge and to dispatch workflows.
- The GitHub CLI, `gh`, signed in.
- To roll back: the Owner or Maintainer role on the `pinecone` project on PyPI.

Nothing in the workflow waits for an approval, and nothing checks the settings
that hold publishing. Before a real run, confirm on the public repository and
on PyPI that:

- the `pypi-prod` environment accepts deployments from `main` only, and
  administrators can't bypass it;
- every trusted publisher of `pinecone` on PyPI names an environment, so a job
  without one can't upload;
- a tag ruleset stops anyone moving or deleting a `v*` tag.

## Release a version

The examples release 10.3.1 on the 10.x line. Replace the line, version and
branch with your own.

### 1. Set the version in a pull request

In a checkout of the line's branch, make a branch for the release. Then, from a
checkout of `main`, write the version into it:

```sh
python3 scripts/release/lines.py set-version --line 10.x 10.3.1 --tree ../sdk-release-10.x
```

`set-version` writes every version file the line lists and refreshes
`uv.lock` and `Cargo.lock`. Commit the result and open a pull request against
the line's branch.

### 2. Check the pull request's head

A pull request to a line branch runs that branch's own CI, which doesn't test
what the release tests. In the internal repository it also runs `main`'s
`line-check.yml`: the line's tests and build, and the public-content scan.

Each push to the pull request starts a new run and cancels the last one. Merge
only when the `Line check` check passes on the head commit.

The check fails on a line that isn't in the registry, and names the line. It
also fails on a pull request from a fork, whose code it never runs; push the
branch to the internal repository instead. It doesn't start when you change a
pull request's base to a line branch; push a commit, or close and reopen the
pull request.

To check any other commit, run the workflow yourself:

```sh
gh workflow run line-check.yml --ref main -f line=10.x -f ref=<branch, tag or SHA>
```

### 3. Merge, then mirror

Merge the pull request, then mirror the line's branch to the public repository:

```sh
scripts/sync_to_public.sh release-10.x --push
```

If `main` changed since the last mirror, mirror it too: the release workflow and
the line registry are read from public `main`.

A line whose registry entry lists `required_runs` also needs each of those
workflows to pass on the public branch at the merged commit. For example, a
line whose old tests only its own workflow can run lists that workflow there.
Run it before the dry run; the plan refuses the commit until it passes.

### 4. Dry run

```sh
gh workflow run release-prod.yaml -R pinecone-io/python-sdk --ref main -f line=10.x
```

`dryRun` is on by default. Without `ref`, the dry run takes the tip of the
line's branch. It tests that commit, builds every file, writes
`release-manifest.json`, and publishes nothing.

The run's summary names the commit, the version, the test counts, the built files
and their SHA-256 digests, and gives the command for the real run.

### 5. Compare the package metadata

Before you publish, compare each new wheel's `METADATA` with the one in the
line's last release, 10.3.0 here:

```sh
gh run download <run id> -R pinecone-io/python-sdk -n dist-all -D new
pip download pinecone==10.3.0 --no-deps --only-binary :all: \
  --platform manylinux2014_x86_64 --python-version 3.12 -d old
diff <(unzip -p old/*.whl '*.dist-info/METADATA') \
     <(unzip -p new/*manylinux*x86_64*.whl '*.dist-info/METADATA')
```

The version should differ, along with any dependency the release meant to
change. Anything else in `Requires-Dist`, `Requires-Python` or the classifiers is
a reason to stop.

### 6. Real run

Run the command the dry run's summary printed. It names the commit the dry run
tested, so a commit merged since then can't ship unseen:

```sh
gh workflow run release-prod.yaml -R pinecone-io/python-sdk --ref main \
  -f line=10.x -f ref=<SHA from the dry run> -f dryRun=false
```

The real run tests and builds the commit again, then uploads it to PyPI, tags
the commit `v10.3.1`, and drafts a GitHub release with the files and the
manifest attached. Only a line whose `docs` is `prod` publishes the docs site.

### 7. Publish the GitHub release

Publish the draft from the command line, with Latest set explicitly:

```sh
gh release edit v10.3.1 -R pinecone-io/python-sdk --draft=false --latest=false
```

Use `--latest=true` only for the current line. The web page's Latest checkbox
is on by default, so publishing an old line's release there would make it
Latest.

### 8. Check Latest and the docs

```sh
gh api repos/pinecone-io/python-sdk/releases/latest --jq .tag_name
```

This names the current line's newest release. The docs site,
<https://sdk.pinecone.io/python/>, shows the current line's version. An old
line's release changes neither.

### 9. Bring the tag back

The tag exists only in the public repository. From a checkout of the internal
repository, bring it back with the branch:

```sh
scripts/sync_from_public.sh release-10.x --push
```

`lines.py` run there reads the internal repository's tags, so a release whose
tag is missing there looks unreleased.

## The current line

The current line differs in three ways:

- Its version pull request goes to `main`. Use
  `lines.py set-version --line 11.x 11.2.0 --tree .`, or
  `scripts/bump_version.py --set 11.2.0 --write`.
- It is released from the commit the workflow runs on, the tip of `main`. A
  `ref` that names any other commit is refused. If `main` moves between the dry
  run and the real run, dry-run again.
- Its release is Latest, and it publishes the docs site.

## If a run fails

Nothing public changes before the `publish` job. If an earlier job fails, fix the
cause and dry-run again.

If `publish` itself failed or was cancelled, some files may already be on PyPI.
Check `https://pypi.org/project/pinecone/<version>/`:

- If no file is there, fix the cause and dry-run again.
- If any file is there, a new dry run is refused, so re-run the failed jobs with
  the command below.

The re-run uploads the files the first attempt built. PyPI accepts a file it
already has, with the same name and the same digests, as a success, so the
upload goes on to the files that are missing.

PyPI refuses a file with the same name and different content. So:

- The workflow doesn't skip existing files, because skipping would hide a
  mismatch.
- Re-run only the failed jobs. Re-running every job rebuilds the files, which
  won't match byte for byte.

If `publish` succeeded and a later job didn't, PyPI has the version and won't
take it again. Re-run only the failed jobs, which reuse the run's files and
manifest:

```sh
gh run rerun <run id> -R pinecone-io/python-sdk --failed
```

If that can't work, finish by hand with the run's manifest:

```sh
gh run download <run id> -R pinecone-io/python-sdk -n release-manifest
python3 scripts/release/manifest.py tag-message --manifest release-manifest.json > message
git tag -a v10.3.1 <SHA> -F message
git push <public remote> refs/tags/v10.3.1
```

Then draft the release with the same options the workflow uses, attaching the
files and `release-manifest.json`. For the current line, publish the docs site
too, then continue from step 7:

```sh
gh workflow run build-and-publish-docs.yaml -R pinecone-io/python-sdk --ref main \
  -f ref=<SHA> -f channel=prod
```

## Roll back a release

A published version can't be replaced: PyPI never accepts the same version
twice, and a release tag must keep pointing at the commit it was made on. To
withdraw a bad release:

1. Yank the version on PyPI, with a reason. This needs the Owner or Maintainer
   role on `pinecone`. A yanked version stays installable by its exact pin, but
   `~=` and range pins stop picking it up.
2. Mark the GitHub release: edit its notes to say it is yanked and why. Don't
   delete the tag or the release.
3. Ship the fix as the next patch version, through the steps above.
4. If it was a security release, update the advisory to name the fixed version.

## What a release keeps

GitHub deletes a run's logs and artifacts after 90 days, so each release keeps
its own record:

- `release-manifest.json`, attached to the GitHub release. It records:
  - the line, the version and the commit;
  - the workflow's commit on `main` and the registry file's blob, which together
    define how the workflow built the release;
  - the run's URL and attempt;
  - each test suite's pass, fail and skip counts on each Python, and the
    integration tests' counts;
  - the tools each build used, with container image digests and runner image
    versions;
  - the SHA-256 of every file.
- The tag's message, which repeats the manifest's key fields and every file's
  digest.

PyPI's provenance for each file names the workflow run that uploaded it. The
manifest maps that run to the commit that was released.

```sh
git cat-file tag v10.3.1
gh release download v10.3.1 -R pinecone-io/python-sdk -p release-manifest.json
```
