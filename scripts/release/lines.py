#!/usr/bin/env python3
"""Read and check the release lines in ``.github/release-lines.toml``.

A line is one major version of the SDK that still gets releases. The registry
holds everything that differs between lines, and lives on main only.

    lines.py validate
        Check the registry, and that main's workflows agree with it.

    lines.py plan --line 10.x [--ref REF] [--publish | --check-only]
        Resolve the commit to release and decide whether it can be released.
        Prints one JSON document for the workflows, with every refusal in it,
        and exits 1 if there is one. ``--publish`` is for a run that uploads,
        and requires the commit to be named in full. ``--check-only`` reads any
        commit, released or not: it skips or downgrades to warnings the guards
        that only matter to a release. It runs nothing from the commit, so it
        leaves ``uv.lock`` to the line's own ``uv sync --locked``.

    lines.py scan-scope --ref REF [--since TAG]
        List the files at a commit that changed since a tag, and git pathspecs
        that exclude every other file from the public-content scan. Without
        ``--since`` every file is in scope.

    lines.py set-version --line 10.x 10.3.1 --tree PATH
        Write a version into a checkout of the line and refresh its locks.

Needs Python 3.11 or newer and only the standard library.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = REPO_ROOT / ".github" / "release-lines.toml"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
LINE_CHOICE_WORKFLOWS = ("release-prod.yaml", "line-check.yml")
LINE_TEST_WORKFLOW = "./.github/workflows/_line-test.yml"

PYPI_INDEX_URL = "https://pypi.org/simple/pinecone/"
PYPI_INDEX_JSON = "application/vnd.pypi.simple.v1+json"
DEFAULT_REPOSITORY = "pinecone-io/python-sdk"

STATUSES = ("current", "maintained", "retired")
DOCS_TARGETS = ("prod", "none")
BACKENDS = ("maturin", "pyproject")

LINE_NAME = re.compile(r"[0-9]+\.x")
FULL_SHA = re.compile(r"[0-9a-f]{40}")
FINAL_VERSION = re.compile(r"v?([0-9]+)\.([0-9]+)\.([0-9]+)")
PATHSPEC_WILDCARD = re.compile(r"([*?\[\\])")
PYTHON_CLASSIFIER = re.compile(r"Programming Language :: Python :: (3\.[0-9]+)")

TOML_VERSION = re.compile(
    r'(^\[(?:project|package)\][^\n]*\n(?:(?!\[)[^\n]*\n)*?version\s*=\s*")([^"\n]+)(")',
    re.MULTILINE,
)
PYTHON_VERSION = re.compile(r'(^(?:__version__|release)\s*=\s*")([^"\n]+)(")', re.MULTILINE)
WHOLE_FILE_VERSION = re.compile(r"(\A\s*)(\S+)(\s*\Z)")

Version = tuple[int, int, int]
Table = dict[str, Any]

SCHEMA_VERSION = 1

SCALAR_KINDS = {"string": str, "boolean": bool, "integer": int, "table": dict}
KIND_NAMES = {
    "string": "a string",
    "boolean": "true or false",
    "integer": "a whole number",
    "table": "a table",
    "strings": "a list of strings",
    "tables": "a list of tables",
}
REGISTRY_FIELDS = {
    "schema": ("integer", True),
    "recipes": ("table", True),
    "lines": ("table", True),
}
RECIPE_FIELDS = {
    "backend": ("string", True),
    "protoc": ("string", False),
    "sdist": ("boolean", True),
    "wheels": ("tables", True),
}
WHEEL_FIELDS = {
    "target": ("string", True),
    "runner": ("string", True),
    "manylinux": ("string", False),
    "install_check": ("boolean", False),
}
LINE_FIELDS = {
    "branch": ("string", True),
    "status": ("string", True),
    "recipe": ("string", True),
    "rust": ("string", False),
    "python": ("strings", True),
    "version_files": ("strings", True),
    "forbid": ("strings", True),
    "required_runs": ("strings", False),
    "build_constraints": ("strings", False),
    "latest": ("boolean", True),
    "docs": ("string", True),
    "notes_header": ("string", True),
    "import_check": ("string", True),
    "suites": ("tables", True),
    "checks": ("table", True),
    "integration": ("table", False),
}
SUITE_FIELDS = {"name": ("string", True), "setup": ("string", True), "run": ("string", True)}
CHECKS_FIELDS = {
    "setup": ("string", True),
    "run": ("strings", True),
    "rust": ("strings", False),
}
INTEGRATION_FIELDS = {
    "setup": ("string", True),
    "run": ("string", True),
    "secrets": ("strings", True),
}


class LinesError(Exception):
    """The command can't produce a result at all, as opposed to a refusal it can report."""


@dataclass
class Findings:
    """What ``plan`` holds against a commit."""

    check_only: bool = False
    refusals: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def refuse(self, message: str) -> None:
        self.refusals.append(message)

    def refuse_release(self, message: str) -> None:
        """Refuse in release mode, warn in ``--check-only``."""
        (self.warnings if self.check_only else self.refusals).append(message)


def final_version(text: str) -> Version | None:
    """``X.Y.Z`` or ``vX.Y.Z`` as numbers; ``None`` for anything else, prereleases included."""
    match = FINAL_VERSION.fullmatch(text)
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def dotted(version: Version) -> str:
    return ".".join(map(str, version))


def major_of(line: str) -> int:
    return int(line.removesuffix(".x"))


def _has_kind(value: object, kind: str) -> bool:
    if kind in SCALAR_KINDS:
        return type(value) is SCALAR_KINDS[kind]
    item = str if kind == "strings" else dict
    return isinstance(value, list) and all(isinstance(entry, item) for entry in value)


def _shape_problems(where: str, table: Table, fields: dict[str, tuple[str, bool]]) -> list[str]:
    problems = [f"{where}: unknown key {key!r}" for key in table if key not in fields]
    for key, (kind, required) in fields.items():
        if key not in table:
            if required:
                problems.append(f"{where}: missing key {key!r}")
        elif not _has_kind(table[key], kind):
            problems.append(f"{where}: {key!r} must be {KIND_NAMES[kind]}")
    return problems


def _recipe_problems(name: str, recipe: Table) -> list[str]:
    where = f"recipes.{name}"
    problems = _shape_problems(where, recipe, RECIPE_FIELDS)
    if problems:
        return problems
    for index, wheel in enumerate(recipe["wheels"]):
        problems += _shape_problems(f"{where}.wheels[{index}]", wheel, WHEEL_FIELDS)
    if problems:
        return problems
    if recipe["backend"] not in BACKENDS:
        problems.append(f"{where}: backend {recipe['backend']!r} is not one of {BACKENDS}")
    if not recipe["wheels"]:
        problems.append(f"{where}: no wheels")
    problems += _duplicate_problems(where, "wheel target", [w["target"] for w in recipe["wheels"]])
    if recipe["backend"] == "maturin" and "protoc" not in recipe:
        problems.append(f"{where}: a maturin recipe needs protoc")
    return problems


def _duplicate_problems(where: str, what: str, values: list[str]) -> list[str]:
    return [
        f"{where}: {what} {value!r} is listed {count} times"
        for value, count in Counter(values).items()
        if count > 1
    ]


def _line_problems(name: str, line: Table, recipes: Table) -> list[str]:
    where = f"lines.{name}"
    problems = _shape_problems(where, line, LINE_FIELDS)
    if problems:
        return problems
    for index, suite in enumerate(line["suites"]):
        problems += _shape_problems(f"{where}.suites[{index}]", suite, SUITE_FIELDS)
    problems += _shape_problems(f"{where}.checks", line["checks"], CHECKS_FIELDS)
    if "integration" in line:
        problems += _shape_problems(f"{where}.integration", line["integration"], INTEGRATION_FIELDS)
    if problems:
        return problems

    if not LINE_NAME.fullmatch(name):
        problems.append(f"{where}: a line is named by its major version, such as 10.x")
    if line["status"] not in STATUSES:
        problems.append(f"{where}: status {line['status']!r} is not one of {STATUSES}")
    if line["docs"] not in DOCS_TARGETS:
        problems.append(f"{where}: docs {line['docs']!r} is not one of {DOCS_TARGETS}")
    if line["status"] != "current":
        if line["latest"]:
            problems.append(f"{where}: latest = true is only for the current line")
        if line["docs"] == "prod":
            problems.append(f'{where}: docs = "prod" is only for the current line')
    if not line["suites"]:
        problems.append(f"{where}: no test suites")
    if not line["checks"]["run"]:
        problems.append(f"{where}.checks: no commands to run")
    problems += _duplicate_problems(where, "suite", [suite["name"] for suite in line["suites"]])
    problems += _duplicate_problems(where, "Python", line["python"])
    problems += [
        f"{where}: Python {python!r} is not a 3.N version"
        for python in line["python"]
        if not re.fullmatch(r"3\.[0-9]+", python)
    ]
    if not line["python"]:
        problems.append(f"{where}: no Python versions")
    if not line["version_files"]:
        problems.append(f"{where}: no version files")
    problems += [
        f"{where}: don't know how to read a version from {path!r}"
        for path in line["version_files"]
        if version_pattern(path) is None
    ]

    recipe = recipes.get(line["recipe"])
    if recipe is None:
        problems.append(f"{where}: no recipe named {line['recipe']!r}")
        return problems
    if recipe.get("backend") == "maturin":
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", line.get("rust", "")):
            problems.append(f"{where}: rust must pin an exact toolchain, such as 1.98.0")
    elif "rust" in line or "rust" in line["checks"]:
        problems.append(f"{where}: rust is set, but recipe {line['recipe']!r} compiles none")
    return problems


def registry_problems(registry: Table) -> list[str]:
    """Everything wrong with the registry on its own, without looking at the workflows."""
    problems = _shape_problems("registry", registry, REGISTRY_FIELDS)
    if problems:
        return problems
    if registry["schema"] != SCHEMA_VERSION:
        return [f"registry: schema must be {SCHEMA_VERSION}, not {registry['schema']}"]
    recipes, lines = registry["recipes"], registry["lines"]
    for name, recipe in recipes.items():
        problems += _recipe_problems(name, recipe)
    for name, line in lines.items():
        problems += _line_problems(name, line, recipes)
    if problems:
        return problems
    current = [name for name, line in lines.items() if line["status"] == "current"]
    if len(current) != 1:
        named = ", ".join(current) or "none"
        problems.append(f"registry: exactly one line must be current, found {named}")
    branches = [line["branch"] for line in lines.values()]
    return problems + _duplicate_problems("registry", "branch", branches)


def _yaml_child(block: list[str], key: str) -> list[str] | None:
    """The lines under ``key`` in a block mapping, or its value when that is on the same line.

    Reads only the plain block style GitHub workflows use, because the standard
    library has no YAML parser. ``None`` means the key isn't there.
    """
    lines = [line for line in block if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return None
    entry = re.compile(rf"""(['"]?){re.escape(key)}\1\s*:(?:\s+(.*))?""")
    depth = _indent(lines[0])
    for position, line in enumerate(lines):
        match = entry.fullmatch(line.strip()) if _indent(line) == depth else None
        if match is None:
            continue
        inline = re.sub(r"(^|\s+)#.*", "", match[2] or "")
        if inline:
            return [inline]
        children = []
        for child in lines[position + 1 :]:
            is_item = _indent(child) == depth and child.lstrip().startswith("- ")
            if _indent(child) <= depth and not is_item:
                break
            children.append(child)
        return children
    return None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _yaml_path(text: str, *keys: str) -> list[str] | None:
    block: list[str] | None = text.splitlines()
    for key in keys:
        block = _yaml_child(block or [], key)
    return block


def _yaml_list(block: list[str]) -> list[str]:
    if len(block) == 1 and block[0].startswith("["):
        items = block[0].strip("[] ").split(",")
    else:
        items = [re.sub(r"\s+#.*", "", line.strip().removeprefix("- ")) for line in block]
    return [item.strip().strip("'\"") for item in items if item.strip()]


def _yaml_keys(block: list[str]) -> list[str]:
    depth = _indent(block[0]) if block else 0
    return [line.strip().split(":")[0].strip("'\"") for line in block if _indent(line) == depth]


def workflow_problems(registry: Table, workflows: Path) -> list[str]:
    """Where main's workflows disagree with the registry.

    A workflow with no ``line`` input, or no call to the line tests, has nothing to compare.
    """
    active = {name: line for name, line in registry["lines"].items() if line["status"] != "retired"}
    problems = []
    for name in LINE_CHOICE_WORKFLOWS:
        path = workflows / name
        if not path.is_file():
            continue
        line_input = _yaml_path(path.read_text(), "on", "workflow_dispatch", "inputs", "line")
        if line_input is None:
            continue
        options = _yaml_list(_yaml_child(line_input, "options") or [])
        if sorted(options) != sorted(active):
            problems.append(
                f"{name}: the line input offers {', '.join(options) or 'nothing'}, "
                f"but the registry's lines are {', '.join(active)}"
            )

    needed = sorted(
        {
            secret
            for line in active.values()
            for secret in line.get("integration", {}).get("secrets", [])
        }
    )
    line_test = workflows / Path(LINE_TEST_WORKFLOW).name
    if line_test.is_file():
        declared = _yaml_path(line_test.read_text(), "on", "workflow_call", "secrets") or []
        problems += [
            f"{line_test.name}: doesn't declare the secret {secret}, "
            "which a line's integration tests need"
            for secret in needed
            if secret not in _yaml_keys(declared)
        ]
    for path in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")]):
        jobs = _yaml_path(path.read_text(), "jobs") or []
        for job_name in _yaml_keys(jobs):
            job = _yaml_child(jobs, job_name) or []
            if _yaml_child(job, "uses") != [LINE_TEST_WORKFLOW]:
                continue
            secrets = _yaml_child(job, "secrets") or []
            if secrets == ["inherit"]:
                problems.append(
                    f"{path.name}: job {job_name} must pass secrets by name, not inherit"
                )
                continue
            passed = _yaml_keys(secrets)
            problems += [
                f"{path.name}: job {job_name} doesn't pass the secret {secret}, "
                "which a line's integration tests need"
                for secret in needed
                if secret not in passed
            ]
    return problems


def load_registry(path: Path) -> Table:
    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise LinesError(f"can't read the release lines: {exc}") from exc


def load_line(registry_path: Path, name: str) -> tuple[Table, Table]:
    """The registry and one of its lines, refusing an invalid registry or a retired line."""
    registry = load_registry(registry_path)
    problems = registry_problems(registry)
    if problems:
        raise LinesError("the registry is invalid: " + "; ".join(problems))
    line = registry["lines"].get(name)
    if line is None:
        raise LinesError(f"no line {name!r} in the registry; it has {', '.join(registry['lines'])}")
    if line["status"] == "retired":
        raise LinesError(f"line {name} is retired and gets no more releases")
    return registry, line


def run_tool(*argv: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise LinesError(f"{argv[0]} is not installed") from exc


def _one_line(output: str) -> str:
    return " ".join(output.split())


def git(repo: Path, *args: str) -> str:
    result = run_tool("git", "-C", str(repo), *args)
    if result.returncode != 0:
        raise LinesError(f"git {args[0]} failed: {_one_line(result.stderr)}")
    return result.stdout.strip()


def _commit_named(repo: Path, name: str) -> str | None:
    result = run_tool(
        "git",
        "-C",
        str(repo),
        "rev-parse",
        "--verify",
        "--quiet",
        "--end-of-options",
        f"{name}^{{commit}}",
    )
    return result.stdout.strip() if result.returncode == 0 else None


def resolve_ref(repo: Path, remote: str, ref: str) -> str:
    """The commit ``ref`` names, preferring the remote's branches to local ones of the same name."""
    names = [ref] if FULL_SHA.fullmatch(ref) else [f"refs/remotes/{remote}/{ref}", ref]
    for name in names:
        commit = _commit_named(repo, name)
        if commit:
            return commit
    raise LinesError(f"{ref!r} names no commit in this repository")


def release_commit(
    repo: Path, remote: str, line: Table, ref: str | None, publish: bool, findings: Findings
) -> str:
    """The commit this run is about.

    For the current line that is the workflow's own commit, because PyPI's provenance names it.
    """
    workflow_commit = os.environ.get("GITHUB_SHA")
    if line["status"] == "current" and workflow_commit and not findings.check_only:
        if ref is not None:
            named = resolve_ref(repo, remote, ref)
            if named != workflow_commit:
                findings.refuse(
                    f"{ref} is {named}, but the current line is released from the commit "
                    f"the workflow runs on, {workflow_commit}"
                )
        return resolve_ref(repo, remote, workflow_commit)
    if publish and (ref is None or not FULL_SHA.fullmatch(ref)):
        findings.refuse(
            f"a run that publishes needs --ref as a full 40-character commit SHA, not {ref!r}"
        )
    return resolve_ref(repo, remote, ref or line["branch"])


@contextmanager
def exported_tree(repo: Path, sha: str) -> Iterator[Path]:
    """The files of a commit in a temporary directory, leaving the checkout alone."""
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", sha], capture_output=True, check=True
    ).stdout
    with tempfile.TemporaryDirectory(prefix="release-line-") as directory:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(directory, filter="data")
        yield Path(directory)


def version_pattern(path: str) -> re.Pattern[str] | None:
    """How ``path`` spells its version: group 2 of the pattern is the version itself."""
    name = Path(path).name
    if name in ("pyproject.toml", "Cargo.toml"):
        return TOML_VERSION
    if name == "__version__":
        return WHOLE_FILE_VERSION
    return PYTHON_VERSION if name.endswith(".py") else None


def read_version(tree: Path, path: str) -> str | None:
    pattern = version_pattern(path)
    file = tree / path
    match = pattern.search(file.read_text()) if pattern and file.is_file() else None
    return match[2] if match else None


def tree_version(name: str, line: Table, tree: Path, findings: Findings) -> str | None:
    """The version the commit carries, refusing files that disagree, or that don't fit the line."""
    versions = {path: read_version(tree, path) for path in line["version_files"]}
    listed = ", ".join(f"{path} has {value or 'none'}" for path, value in versions.items())
    found = set(versions.values())
    if len(found) != 1 or None in found:
        findings.refuse(f"the version files disagree: {listed}")
        return None
    version = str(found.pop())
    numbers = final_version(version)
    if numbers is None or version.startswith("v"):
        findings.refuse(f"{version} is not a final version (X.Y.Z)")
        return None
    if numbers[0] != major_of(name):
        findings.refuse(f"version {version} doesn't belong to line {name}: {listed}")
    return version


def check_pythons(line: Table, tree: Path, findings: Findings) -> None:
    pyproject = tomllib.loads((tree / "pyproject.toml").read_text())
    classifiers = pyproject.get("project", {}).get("classifiers", [])
    declared = [m[1] for text in classifiers if (m := PYTHON_CLASSIFIER.fullmatch(text))]
    if sorted(declared) != sorted(line["python"]):
        findings.refuse(
            f"the registry's Pythons ({', '.join(line['python'])}) differ from the classifiers "
            f"in pyproject.toml ({', '.join(declared) or 'none'})"
        )


def check_locks(backend: str, tree: Path, findings: Findings) -> None:
    """Refuse a lock that doesn't match the project.

    ``uv lock`` can run the tree's build backend, ``.venv`` or ``.python-version``,
    so a check of a commit nobody may have reviewed leaves ``uv.lock`` alone.
    """
    checks = {}
    if not findings.check_only:
        checks["uv.lock"] = ["uv", "lock", "--check", "--directory", str(tree)]
    if backend == "maturin":
        manifest = str(tree / "rust" / "Cargo.toml")
        checks["Cargo.lock"] = [
            "cargo",
            "metadata",
            "--locked",
            "--format-version=1",
            "--manifest-path",
            manifest,
        ]
    for lock, command in checks.items():
        result = run_tool(*command)
        if result.returncode != 0:
            findings.refuse_release(
                f"{lock} doesn't match the project at this commit: {_one_line(result.stderr)}"
            )


def check_on_branch(repo: Path, remote: str, branch: str, sha: str, findings: Findings) -> None:
    tip = _commit_named(repo, f"refs/remotes/{remote}/{branch}")
    if tip is None:
        findings.refuse_release(f"{remote} has no branch {branch}")
        return
    result = run_tool("git", "-C", str(repo), "merge-base", "--is-ancestor", sha, tip)
    if result.returncode != 0:
        yet = " yet" if findings.check_only else ""
        findings.refuse_release(f"{sha} is not on {branch}{yet}")


def previous_final_tag(repo: Path, sha: str) -> str | None:
    """The highest final tag that is an ancestor of ``sha``."""
    merged = {tag: final_version(tag) for tag in git(repo, "tag", "--merged", sha).splitlines()}
    finals = {tag: version for tag, version in merged.items() if version}
    return max(finals, key=lambda tag: finals[tag], default=None)


def line_start_tag(repo: Path, remote: str, registry: Table, name: str, sha: str) -> str | None:
    """The line's highest final tag where ``sha`` meets the current line's branch.

    A line branch starts at a release of the current line's history, so that is
    where the line's own changes begin. ``None`` when there is no such tag.
    """
    (current,) = [line for line in registry["lines"].values() if line["status"] == "current"]
    tip = _commit_named(repo, f"refs/remotes/{remote}/{current['branch']}")
    if tip is None:
        return None
    base = run_tool("git", "-C", str(repo), "merge-base", sha, tip)
    if base.returncode != 0:
        return None
    merged = git(repo, "tag", "--merged", base.stdout.strip()).splitlines()
    in_line = {
        tag: version
        for tag in merged
        if (version := final_version(tag)) and version[0] == major_of(name)
    }
    return max(in_line, key=lambda tag: in_line[tag], default=None)


def _git_paths(repo: Path, *args: str) -> list[str]:
    result = run_tool("git", "-C", str(repo), *args)
    if result.returncode != 0:
        raise LinesError(f"git {args[0]} failed: {_one_line(result.stderr)}")
    return [path for path in result.stdout.split("\0") if path]


def scan_scope(repo: Path, ref: str, since: str | None) -> Table:
    """The files at ``ref`` that changed since ``since``, and pathspecs excluding the rest.

    A path that a pathspec list can't spell exactly, one with a line break or
    surrounding blanks, is never excluded, so it is scanned rather than missed.
    """
    sha = resolve_ref(repo, "origin", ref)
    files = _git_paths(repo, "ls-tree", "-r", "-z", "--name-only", sha)
    if since is None:
        changed = set(files)
    else:
        start = resolve_ref(repo, "origin", since)
        changed = set(_git_paths(repo, "diff", "--name-only", "-z", start, sha))
    exclude = [
        PATHSPEC_WILDCARD.sub(r"\\\1", path)
        for path in files
        if path not in changed and "\n" not in path and path == path.strip(" \t")
    ]
    return {
        "sha": sha,
        "since": since,
        "changed": [path for path in files if path in changed],
        "exclude": exclude,
    }


def check_against_tags(
    repo: Path, remote: str, version: str, previous: str | None, findings: Findings
) -> None:
    tag = f"v{version}"
    numbers = final_version(version)
    assert numbers is not None  # noqa: S101
    tags = set(git(repo, "tag").splitlines())
    if not findings.check_only:
        listed = git(repo, "ls-remote", "--tags", "--refs", remote).splitlines()
        tags |= {entry.partition("refs/tags/")[2] for entry in listed}
    in_major = [found for t in tags if (found := final_version(t)) and found[0] == numbers[0]]
    if previous is None:
        findings.refuse_release("no final release tag is an ancestor of this commit")
    if tag in tags:
        findings.refuse_release(f"{tag} is already tagged")
    elif in_major and numbers <= max(in_major):
        findings.refuse_release(
            f"{version} is not above {dotted(max(in_major))}, the line's highest final tag"
        )


def fetch_json(url: str, headers: dict[str, str]) -> Any:
    request = urllib.request.Request(url, headers=headers)  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            return json.load(response)
    except (OSError, ValueError) as exc:
        raise LinesError(f"can't read {url}: {exc}") from exc


def check_against_pypi(version: str, findings: Findings) -> None:
    published = fetch_json(PYPI_INDEX_URL, {"Accept": PYPI_INDEX_JSON})["versions"]
    numbers = final_version(version)
    assert numbers is not None  # noqa: S101
    in_major = [found for v in published if (found := final_version(v)) and found[0] == numbers[0]]
    if version in published:
        findings.refuse(f"{version} is already on PyPI")
    elif in_major and numbers <= max(in_major):
        findings.refuse(
            f"{version} is not above {dotted(max(in_major))}, the line's highest version on PyPI"
        )


def required_run_urls(workflows: list[str], sha: str, findings: Findings) -> dict[str, str]:
    """The successful run of each workflow at exactly ``sha``, refusing a workflow without one."""
    server = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    repository = os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPOSITORY)
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    urls = {}
    for workflow in workflows:
        runs = fetch_json(
            f"{server}/repos/{repository}/actions/workflows/{workflow}/runs"
            f"?head_sha={sha}&status=success&per_page=100",
            headers,
        )["workflow_runs"]
        passed = [r for r in runs if r["head_sha"] == sha and r["conclusion"] == "success"]
        if passed:
            urls[workflow] = passed[0]["html_url"]
        else:
            findings.refuse(f"{workflow} has no successful run at {sha}")
    return urls


def line_settings(registry: Table, name: str) -> Table:
    """The part of a plan that is the same for every commit of the line."""
    line = registry["lines"][name]
    recipe = registry["recipes"][line["recipe"]]
    wheels = [{"install_check": True, **wheel} for wheel in recipe["wheels"]]
    return {
        "line": name,
        "branch": line["branch"],
        "python": line["python"],
        "rust": line.get("rust"),
        "suites": line["suites"],
        "checks": {"rust": [], **line["checks"]},
        "integration": line.get("integration"),
        "recipe": {"name": line["recipe"], "protoc": None, **recipe, "wheels": wheels},
        "build_constraints": line.get("build_constraints", []),
        "import_check": line["import_check"],
        "forbid": line["forbid"],
        "latest": line["latest"],
        "docs": line["docs"],
        "notes_header": line["notes_header"],
    }


def make_plan(
    registry_path: Path,
    name: str,
    ref: str | None,
    *,
    repo: Path,
    remote: str = "origin",
    publish: bool = False,
    check_only: bool = False,
) -> Table:
    """Everything the release workflows need to know about one commit of one line."""
    registry, line = load_line(registry_path, name)
    if git(repo, "rev-parse", "--is-shallow-repository") == "true":
        raise LinesError("this clone is shallow; fetch its full history and tags")
    recipe = registry["recipes"][line["recipe"]]
    findings = Findings(check_only)
    sha = release_commit(repo, remote, line, ref, publish, findings)
    previous = previous_final_tag(repo, sha)
    start = line_start_tag(repo, remote, registry, name, sha)

    check_on_branch(repo, remote, line["branch"], sha, findings)
    with exported_tree(repo, sha) as tree:
        version = tree_version(name, line, tree, findings)
        check_pythons(line, tree, findings)
        check_locks(recipe["backend"], tree, findings)
    if version:
        check_against_tags(repo, remote, version, previous, findings)
        if not check_only:
            check_against_pypi(version, findings)
    required = line.get("required_runs", [])
    runs = {} if check_only else required_run_urls(required, sha, findings)

    return {
        **line_settings(registry, name),
        "sha": sha,
        "version": version,
        "previous_tag": previous,
        "start_tag": start,
        "required_runs": runs,
        "refusals": findings.refusals,
        "warnings": findings.warnings,
    }


def set_version(registry_path: Path, name: str, version: str, tree: Path) -> None:
    """Write ``version`` into a checkout of the line, then refresh its locks.

    Nothing is written unless every version file can be.
    """
    registry, line = load_line(registry_path, name)
    numbers = final_version(version)
    if numbers is None or version.startswith("v"):
        raise LinesError(f"{version!r} is not a final version (X.Y.Z)")
    if numbers[0] != major_of(name):
        raise LinesError(f"version {version} doesn't belong to line {name}")
    rewritten = {}
    for path in line["version_files"]:
        current = read_version(tree, path)
        if current is None:
            raise LinesError(f"{path} has no version to replace in {tree}")
        if not current.startswith(f"{major_of(name)}."):
            raise LinesError(f"{tree} is not a checkout of line {name}: {path} has {current}")
        pattern = version_pattern(path)
        assert pattern is not None  # noqa: S101
        rewritten[path] = pattern.sub(
            lambda match: match[1] + version + match[3], (tree / path).read_text(), count=1
        )
    for path, text in rewritten.items():
        (tree / path).write_text(text)

    commands = [["uv", "lock", "--directory", str(tree)]]
    if registry["recipes"][line["recipe"]]["backend"] == "maturin":
        manifest = str(tree / "rust" / "Cargo.toml")
        commands.append(["cargo", "update", "--workspace", "--manifest-path", manifest])
    for command in commands:
        result = run_tool(*command)
        if result.returncode != 0:
            raise LinesError(f"{' '.join(command[:2])} failed: {_one_line(result.stderr)}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="check the registry and main's workflows")
    validate.add_argument("--workflows", type=Path, default=WORKFLOWS)

    plan = commands.add_parser("plan", help="resolve and check the commit to release")
    plan.add_argument("--line", required=True)
    plan.add_argument("--ref", help="branch, tag or commit; default: the tip of the line's branch")
    plan.add_argument("--repo", type=Path, default=REPO_ROOT)
    plan.add_argument("--remote", default="origin")
    mode = plan.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="apply the rules for a real release")
    mode.add_argument(
        "--check-only", action="store_true", help="read a commit without releasing it"
    )

    scope = commands.add_parser("scan-scope", help="list the files changed since a tag")
    scope.add_argument("--ref", required=True)
    scope.add_argument("--since", help="tag the line starts at; default: scan every file")
    scope.add_argument("--repo", type=Path, default=REPO_ROOT)

    set_version_command = commands.add_parser("set-version", help="write a version and re-lock")
    set_version_command.add_argument("--line", required=True)
    set_version_command.add_argument("version")
    set_version_command.add_argument("--tree", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    problems: list[str] = []
    warnings: list[str] = []
    try:
        if args.command == "validate":
            registry = load_registry(args.registry)
            problems = registry_problems(registry) or workflow_problems(registry, args.workflows)
        elif args.command == "plan":
            plan = make_plan(
                args.registry,
                args.line,
                args.ref or None,
                repo=args.repo,
                remote=args.remote,
                publish=args.publish,
                check_only=args.check_only,
            )
            print(json.dumps(plan))
            problems, warnings = plan["refusals"], plan["warnings"]
        elif args.command == "scan-scope":
            print(json.dumps(scan_scope(args.repo, args.ref, args.since or None)))
        else:
            set_version(args.registry, args.line, args.version, args.tree)
    except LinesError as exc:
        problems = [str(exc)]
    for warning in warnings:
        print(f"::warning::{warning}", file=sys.stderr)
    for problem in problems:
        print(f"::error::{problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
