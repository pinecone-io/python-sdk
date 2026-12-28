#!/usr/bin/env python3
"""Write and read the manifest of one release: what was released, from what, and what gated it.

The manifest is kept with the release rather than the run, which GitHub deletes
after 90 days: it is attached to the GitHub release, and the tag's message
summarizes it. Every command reads the plan that ``lines.py plan`` printed from
the ``PLAN`` environment variable, and the run from GitHub's own variables.

    manifest.py write --dist dist --sums SHA256SUMS --tools DIR --junit DIR
                      --registry-blob SHA --out release-manifest.json
                      [--dry-run] [--tests-skipped]
        Check the run's test reports, tool records and files, then write the manifest.

    manifest.py tag-message --manifest release-manifest.json
        Print the message for the release's annotated tag.

    manifest.py summary [--manifest release-manifest.json] [--dry-run] [--tests-skipped]
        Print the run's summary, with the commands left for a person. Reads the
        result of each job from ``RESULTS``, the workflow's ``toJSON(needs)``.

Needs Python 3.11 or newer and only the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

SCHEMA_VERSION = 1
WORKFLOW = ".github/workflows/release-prod.yaml"
REGISTRY = ".github/release-lines.toml"
RUNBOOK = "RELEASING.md"
JOBS = ("plan", "test", "build", "manifest", "publish", "tag", "github-release", "publish-docs")
AFTER_PUBLISH = ("tag", "github-release", "publish-docs")

Table = dict[str, Any]


class ManifestError(Exception):
    """A report or record can't be read at all."""


def junit_counts(report: Path) -> Table:
    """Pass, fail, error and skip counts of a JUnit report, summed over its suites."""
    try:
        root = ElementTree.parse(report).getroot()  # noqa: S314
    except (OSError, ElementTree.ParseError) as exc:
        raise ManifestError(f"can't read {report.name}: {exc}") from exc
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        raise ManifestError(f"{report.name} has no test suite")
    counts = {
        key: sum(int(suite.get(key, "0")) for suite in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }
    return {
        "tests": counts["tests"],
        "passed": counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
        "failed": counts["failures"],
        "errors": counts["errors"],
        "skipped": counts["skipped"],
    }


def gate_problems(what: str, counts: Table) -> list[str]:
    if counts["failed"] or counts["errors"]:
        return [f"{what} has {counts['failed']} failures and {counts['errors']} errors"]
    if not counts["passed"]:
        return [f"{what} passed no tests"]
    return []


def test_results(plan: Table, junit: Path, skipped: bool) -> tuple[Table, list[str]]:
    """Every suite on every Python, and the integration run, from the line's JUnit reports."""
    tests: Table = {"skipped": skipped, "suites": [], "integration": None}
    tests["required_runs"] = plan.get("required_runs", {})
    if skipped:
        return tests, []
    problems = []
    line = plan["line"]
    for suite in plan["suites"]:
        for python in plan["python"]:
            report = junit / f"{line}-{suite['name']}-py{python}.xml"
            what = f"{suite['name']} on Python {python}"
            if not report.is_file():
                problems.append(f"no JUnit report for {what}: {report.name}")
                continue
            counts = junit_counts(report)
            problems += gate_problems(what, counts)
            tests["suites"].append({"name": suite["name"], "python": python, **counts})
    if plan.get("integration") is not None:
        reports = sorted(junit.glob(f"{line}-integration-py*.xml"))
        if len(reports) != 1:
            problems.append(f"expected one integration report, found {len(reports)}")
        else:
            python = reports[0].stem.rpartition("-py")[2]
            counts = junit_counts(reports[0])
            problems += gate_problems(f"integration on Python {python}", counts)
            tests["integration"] = {"python": python, **counts}
    return tests, problems


def tool_records(plan: Table, tools: Path) -> tuple[list[Table], list[str]]:
    """The tools each build job recorded, refusing a job that recorded none."""
    records = []
    for path in sorted(tools.rglob("tools.json")):
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, ValueError) as exc:
            raise ManifestError(f"can't read {path}: {exc}") from exc
    records.sort(key=lambda record: record["job"])
    expected = {f"wheel {wheel['target']}" for wheel in plan["recipe"]["wheels"]}
    if plan["recipe"]["sdist"]:
        expected.add("sdist")
    found = [record["job"] for record in records]
    problems = [f"no tool record from the {job} job" for job in sorted(expected - set(found))]
    problems += [f"unexpected tool record from {job}" for job in sorted(set(found) - expected)]
    return records, problems


def file_digests(dist: Path, sums: Path) -> tuple[list[Table], list[str]]:
    """Each file's digest, refusing a set that differs from the one the build checked."""
    files = [
        {
            "name": path.name,
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(dist.iterdir())
    ]
    computed = "".join(f"{file['sha256']}  {file['name']}\n" for file in files)
    if not files:
        return files, [f"no files in {dist}"]
    if computed != sums.read_text():
        return files, [f"the files in {dist} differ from the digests in {sums.name}"]
    return files, []


def run_record() -> Table:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    run_id, attempt = os.environ.get("GITHUB_RUN_ID", ""), os.environ.get("GITHUB_RUN_ATTEMPT", "")
    return {
        "repository": repository,
        "id": run_id,
        "attempt": attempt,
        "url": f"{server}/{repository}/actions/runs/{run_id}/attempts/{attempt}",
    }


def build_manifest(args: argparse.Namespace, plan: Table) -> tuple[Table, list[str]]:
    problems = []
    if args.tests_skipped and not args.dry_run:
        problems.append("tests can be skipped only in a dry run")
    if not plan.get("version"):
        problems.append("the plan names no version")
    tests, found = test_results(plan, args.junit, args.tests_skipped)
    problems += found
    tools, found = tool_records(plan, args.tools)
    problems += found
    files, found = file_digests(args.dist, args.sums)
    problems += found
    manifest = {
        "schema": SCHEMA_VERSION,
        "line": plan["line"],
        "version": plan.get("version"),
        "sha": plan["sha"],
        "branch": plan["branch"],
        "previous_tag": plan.get("previous_tag"),
        "dry_run": args.dry_run,
        "definition": {
            "workflow": WORKFLOW,
            "workflow_sha": os.environ.get("GITHUB_SHA", ""),
            "registry": REGISTRY,
            "registry_blob": args.registry_blob,
        },
        "run": run_record(),
        "release": {"latest": plan["latest"], "docs": plan["docs"]},
        "tests": tests,
        "tools": tools,
        "files": files,
    }
    return manifest, problems


def counts_text(counts: Table) -> str:
    return (
        f"{counts['passed']} passed, {counts['failed']} failed, "
        f"{counts['errors']} errors, {counts['skipped']} skipped"
    )


def tag_message(manifest: Table) -> str:
    tests = manifest["tests"]
    lines = [
        f"Release {manifest['version']} of line {manifest['line']}",
        "",
        f"line: {manifest['line']}",
        f"version: {manifest['version']}",
        f"commit: {manifest['sha']}",
        f"workflow: {manifest['definition']['workflow_sha']} {manifest['definition']['workflow']}",
        f"registry: {manifest['definition']['registry_blob']} {manifest['definition']['registry']}",
        f"run: {manifest['run']['url']}",
    ]
    lines += [
        f"tests: {suite['name']} py{suite['python']}: {counts_text(suite)}"
        for suite in tests["suites"]
    ]
    if tests["integration"]:
        integration = tests["integration"]
        lines.append(f"tests: integration py{integration['python']}: {counts_text(integration)}")
    lines += [f"required run: {name} {url}" for name, url in tests["required_runs"].items()]
    lines += [f"sha256: {file['sha256']}  {file['name']}" for file in manifest["files"]]
    lines += ["", "The full manifest is release-manifest.json, attached to the GitHub release."]
    return "\n".join(lines) + "\n"


def _results_table(results: Table) -> list[str]:
    rows = ["| Job | Result |", "|---|---|"]
    rows += [f"| {job} | {results.get(job, {}).get('result', 'not run')} |" for job in JOBS]
    return rows


def _tests_section(manifest: Table | None, tests_skipped: bool) -> list[str]:
    if tests_skipped:
        return ["**Tests were skipped** (`skipTests`), so this run can't be released as is."]
    if manifest is None:
        return ["No manifest was written, so this run has no test counts."]
    tests = manifest["tests"]
    rows = ["| Suite | Python | Passed | Failed | Errors | Skipped |", "|---|---|---|---|---|---|"]
    entries = [*tests["suites"]]
    if tests["integration"]:
        entries.append({"name": "integration", **tests["integration"]})
    rows += [
        f"| {e['name']} | {e['python']} | {e['passed']} | {e['failed']} | "
        f"{e['errors']} | {e['skipped']} |"
        for e in entries
    ]
    rows += [f"\nRequired run: [{name}]({url})" for name, url in tests["required_runs"].items()]
    return rows


def _files_section(manifest: Table | None) -> list[str]:
    if manifest is None:
        return []
    rows = ["### Files", "", "| File | SHA-256 |", "|---|---|"]
    rows += [f"| `{file['name']}` | `{file['sha256']}` |" for file in manifest["files"]]
    return [*rows, ""]


def _next_steps(plan: Table, results: Table, dry_run: bool, tests_skipped: bool) -> list[str]:
    repository = os.environ.get("GITHUB_REPOSITORY", "pinecone-io/python-sdk")
    passed = {job for job in JOBS if results.get(job, {}).get("result") == "success"}
    tag = f"v{plan['version']}"
    latest = "true" if plan["latest"] else "false"
    sync = f"scripts/sync_from_public.sh {plan['branch']} --push"
    if dry_run:
        if "manifest" not in passed or tests_skipped:
            return ["Nothing to release from this run: fix what failed and dry-run again."]
        return [
            f"1. Compare each wheel's `METADATA` with {plan['previous_tag']}'s (see {RUNBOOK}).",
            "2. Release exactly the commit this run tested:",
            "",
            "   ```",
            f"   gh workflow run release-prod.yaml -R {repository} --ref main "
            f"-f line={plan['line']} -f ref={plan['sha']} -f dryRun=false",
            "   ```",
        ]
    outcomes = {job: results.get(job, {}).get("result", "not run") for job in JOBS}
    run_id = os.environ.get("GITHUB_RUN_ID") or "<run id>"
    rerun = ["", "```", f"gh run rerun {run_id} -R {repository} --failed", "```"]
    if outcomes["publish"] == "skipped":
        return ["Nothing was published. Fix what failed and dry-run again."]
    if outcomes["publish"] != "success":
        return [
            f"**The publish job did not succeed ({outcomes['publish']}), so some files may "
            "already be on PyPI.** "
            f"Check https://pypi.org/project/pinecone/{plan['version']}/. "
            "If any file is there, don't dry-run again: re-run this run's failed jobs, "
            "which upload the same files:",
            *rerun,
            "",
            "If no file is there, fix what failed and dry-run again.",
        ]
    unfinished = [
        f"{job} ({outcomes[job]})"
        for job in AFTER_PUBLISH
        if outcomes[job] != "success"
        and not (job == "publish-docs" and outcomes[job] == "skipped" and plan["docs"] != "prod")
    ]
    steps = []
    if unfinished:
        steps += [
            f"**{plan['version']} is on PyPI, but these jobs did not finish: "
            f"{', '.join(unfinished)}.** PyPI won't take {plan['version']} again. "
            f"Re-run this run's failed jobs, or finish by hand ({RUNBOOK}):",
            *rerun,
            "",
        ]
    if "github-release" not in passed:
        return steps
    steps += [
        "1. Publish the draft release with Latest set explicitly, not through the web page:",
        "",
        "   ```",
        f"   gh release edit {tag} -R {repository} --draft=false --latest={latest}",
        "   ```",
        "2. Check which release GitHub shows as Latest, and the docs site.",
        "3. Bring the tag back to the internal repository, from a checkout of it:",
        "",
        "   ```",
        f"   {sync}",
        "   ```",
    ]
    return steps


def summary(plan: Table | None, manifest: Table | None, args: argparse.Namespace) -> str:
    results = json.loads(os.environ.get("RESULTS") or "{}")
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repository = os.environ.get("GITHUB_REPOSITORY", "pinecone-io/python-sdk")
    kind = "dry run" if args.dry_run else "release"
    runbook = f"[{RUNBOOK}]({server}/{repository}/blob/main/{RUNBOOK})"
    if not plan:
        return (
            "\n".join(
                [
                    f"## Release ({kind}): refused before a plan",
                    "",
                    "The plan job refused this run; its log names every reason.",
                    "",
                    *_results_table(results),
                    "",
                    f"Runbook: {runbook}",
                ]
            )
            + "\n"
        )
    latest = "yes" if plan["latest"] else "no"
    docs = "sdk.pinecone.io/python/" if plan["docs"] == "prod" else "none"
    out = [
        f"## {plan['line']} {plan.get('version') or '(no version)'} ({kind})",
        "",
        "| | |",
        "|---|---|",
        f"| Line | {plan['line']}, branch `{plan['branch']}` |",
        f"| Commit | `{plan['sha']}` |",
        f"| Version | {plan.get('version') or 'none'} |",
        f"| Previous release | {plan.get('previous_tag') or 'none'} |",
        f"| Latest on GitHub | {latest} |",
        f"| Docs | {docs} |",
        "",
        *_results_table(results),
        "",
        "### Tests",
        "",
        *_tests_section(manifest, args.tests_skipped),
        "",
        *_files_section(manifest),
    ]
    if plan.get("refusals"):
        out += ["### Refused", "", *(f"- {refusal}" for refusal in plan["refusals"]), ""]
    out += ["### Next", "", *_next_steps(plan, results, args.dry_run, args.tests_skipped)]
    out += ["", f"Runbook, including rollback: {runbook}"]
    return "\n".join(out) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    write = commands.add_parser("write", help="check the run and write the manifest")
    write.add_argument("--dist", type=Path, required=True)
    write.add_argument("--sums", type=Path, required=True)
    write.add_argument("--tools", type=Path, required=True)
    write.add_argument("--junit", type=Path, required=True)
    write.add_argument("--registry-blob", required=True)
    write.add_argument("--out", type=Path, required=True)

    tag = commands.add_parser("tag-message", help="print the annotated tag's message")
    tag.add_argument("--manifest", type=Path, required=True)

    summarize = commands.add_parser("summary", help="print the run's summary")
    summarize.add_argument("--manifest", type=Path)

    for command in (write, summarize):
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--tests-skipped", action="store_true")
    return parser


def _read_json(path: Path | None) -> Table | None:
    if path is None or not path.is_file():
        return None
    try:
        loaded: Table = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ManifestError(f"can't read {path}: {exc}") from exc
    return loaded


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    problems: list[str] = []
    try:
        if args.command == "write":
            manifest, problems = build_manifest(args, json.loads(os.environ["PLAN"]))
            if not problems:
                args.out.write_text(json.dumps(manifest, indent=2) + "\n")
                print(args.out.read_text(), end="")
        elif args.command == "tag-message":
            recorded = _read_json(args.manifest)
            if recorded is None:
                raise ManifestError(f"no manifest at {args.manifest}")
            print(tag_message(recorded), end="")
        else:
            plan = json.loads(os.environ.get("PLAN") or "null")
            print(summary(plan, _read_json(args.manifest), args), end="")
    except ManifestError as exc:
        problems = [" ".join(str(exc).split())]
    for problem in problems:
        print(f"::error::{problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
