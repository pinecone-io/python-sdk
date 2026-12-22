"""Tests for the release build: scripts/release/artifacts.py and _line-build.yml.

The packages under test are written by hand, so each one differs from a good
package in exactly one way.
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

tomllib: Any = pytest.importorskip("tomllib", reason="lines.py needs Python 3.11 or newer")

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts" / "release"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "_line-build.yml"


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"release_build_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


artifacts = load("artifacts")
lines = load("lines")

REGISTRY: dict[str, Any] = lines.load_registry(lines.REGISTRY)
THIS_PYTHON = f"{sys.version_info[0]}.{sys.version_info[1]}"
LINUX = "cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64"
PURE = "py3-none-any"

needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")


def plan(**changes: Any) -> dict[str, Any]:
    recipe = {"name": "pure", "backend": "pyproject", "sdist": True, "wheels": [{"target": PURE}]}
    base = {"line": "10.x", "python": [THIS_PYTHON], "rust": None, "forbid": ["orjson"]}
    return {**base, "recipe": recipe, "import_check": "import pinecone.client", **changes}


def write_wheel(
    dist: Path,
    version: str = "10.3.1",
    tag: str = PURE,
    requires: tuple[str, ...] = (),
    reports: str | None = None,
    **modules: str,
) -> Path:
    dist.mkdir(exist_ok=True)
    files = {
        "pinecone/__init__.py": f'__version__ = "{reports or version}"\n',
        "pinecone/client.py": "",
        **{f"pinecone/{name}.py": source for name, source in modules.items()},
    }
    info = f"pinecone-{version}.dist-info"
    requirements = "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    files[f"{info}/METADATA"] = (
        f"Metadata-Version: 2.4\nName: pinecone\nVersion: {version}\n{requirements}"
    )
    files[f"{info}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: hatchling 1.29.0\nRoot-Is-Purelib: true\nTag: {tag}\n"
    )
    files[f"{info}/RECORD"] = "".join(f"{name},,\n" for name in [*files, f"{info}/RECORD"])
    path = dist / f"pinecone-{version}-{tag}.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def write_sdist(dist: Path, version: str = "10.3.1", requires: tuple[str, ...] = ()) -> Path:
    dist.mkdir(exist_ok=True)
    text = f"Metadata-Version: 2.4\nName: pinecone\nVersion: {version}\n"
    text += "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    path = dist / f"pinecone-{version}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in {"PKG-INFO": text, "tests/oracle.py": "import orjson\n"}.items():
            member = tarfile.TarInfo(f"pinecone-{version}/{name}")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data.encode()))
    return path


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    return tmp_path / "dist"


@pytest.fixture
def no_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(artifacts, "install", lambda *_: Path("python"))
    monkeypatch.setattr(artifacts, "installed_packages", lambda _: {"pinecone"})


@pytest.mark.usefixtures("no_install")
def test_a_package_without_forbidden_packages_passes(dist: Path) -> None:
    write_wheel(dist, requires=("httpx>=0.27", "orjson-stubs"), a="from . import orjson\n")
    write_sdist(dist)
    assert artifacts.forbidden_problems(plan(), dist) == []


@pytest.mark.usefixtures("no_install")
@pytest.mark.parametrize("requirement", ["orjson>=3.11", 'OrJSON[x]; extra == "fast"', "orjson"])
def test_a_declared_forbidden_package_is_refused(dist: Path, requirement: str) -> None:
    write_wheel(dist, requires=("httpx", requirement))
    write_sdist(dist, requires=(requirement,))
    declared = f"declares the forbidden package orjson: Requires-Dist: {requirement}"
    assert artifacts.forbidden_problems(plan(), dist) == [
        f"pinecone-10.3.1-py3-none-any.whl {declared}",
        f"pinecone-10.3.1.tar.gz {declared}",
    ]


@pytest.mark.usefixtures("no_install")
@pytest.mark.parametrize(
    "statement",
    ["import orjson", "import json, orjson as fast", "from orjson import loads", "import orjson.x"],
)
def test_a_forbidden_import_inside_a_function_is_refused(dist: Path, statement: str) -> None:
    write_wheel(dist, codec=f"class A:\n    def f(self):\n        {statement}\n")
    assert artifacts.forbidden_problems(plan(), dist) == [
        "pinecone-10.3.1-py3-none-any.whl imports the forbidden package orjson: pinecone/codec.py:3"
    ]


@pytest.mark.usefixtures("no_install")
def test_every_wheel_is_scanned_for_imports(dist: Path) -> None:
    write_wheel(dist, tag=LINUX)
    write_wheel(dist, tag="cp310-abi3-win_amd64", codec="import orjson\n")
    (problem,) = artifacts.forbidden_problems(plan(), dist)
    assert "win_amd64.whl imports the forbidden package orjson" in problem


def test_a_forbidden_package_that_another_one_brings_in_is_refused(
    dist: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_wheel(dist)
    monkeypatch.setattr(artifacts, "install", lambda *_: Path("python"))
    monkeypatch.setattr(artifacts, "installed_packages", lambda _: {"pinecone", "orjson"})
    assert artifacts.forbidden_problems(plan(), dist) == [
        f"installing the wheel on Python {THIS_PYTHON} brings in the forbidden package orjson"
    ]


@pytest.mark.usefixtures("no_install")
def test_code_that_does_not_parse_is_an_error(dist: Path) -> None:
    write_wheel(dist, broken="def (:\n")
    with pytest.raises(artifacts.ArtifactError, match=r"can't parse pinecone/broken\.py"):
        artifacts.forbidden_problems(plan(), dist)


def test_no_wheels_is_an_error_not_a_pass(dist: Path) -> None:
    write_sdist(dist)
    with pytest.raises(artifacts.ArtifactError, match="no wheels"):
        artifacts.forbidden_problems(plan(), dist)


@needs_uv
@pytest.mark.parametrize(
    ("wheel", "import_check", "passes"),
    [
        ({}, "import pinecone.client", True),
        ({"reports": "10.3.0"}, "import pinecone.client", False),
        ({}, "import pinecone.missing", False),
        ({}, "\nimport pinecone.client\nassert False\n", False),
    ],
    ids=["good", "wrong-version", "missing-module", "failed-assertion"],
)
def test_the_wheel_is_installed_and_checked(
    dist: Path,
    capsys: pytest.CaptureFixture[str],
    wheel: dict[str, Any],
    import_check: str,
    passes: bool,
) -> None:
    write_wheel(dist, **wheel)
    problems = artifacts.install_problems(plan(import_check=import_check), dist, "10.3.1")
    failure = f"pinecone-10.3.1-py3-none-any.whl fails its import check on Python {THIS_PYTHON}"
    assert problems == ([] if passes else [failure])
    assert ("OK: pinecone 10.3.1" in capsys.readouterr().out) is passes


@needs_uv
def test_only_the_wheel_is_installed(dist: Path, tmp_path: Path) -> None:
    python = artifacts.install(write_wheel(dist), THIS_PYTHON, tmp_path)
    assert artifacts.installed_packages(python) == {"pinecone"}


def test_the_linux_wheel_is_the_one_installed(dist: Path) -> None:
    linux = write_wheel(dist, tag=LINUX)
    write_wheel(dist, tag="cp310-abi3-musllinux_1_2_x86_64")
    write_wheel(dist, tag="cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64")
    write_wheel(dist, tag="cp310-abi3-macosx_10_12_x86_64")
    assert artifacts.installable_wheel(dist) == linux
    linux.unlink()
    with pytest.raises(artifacts.ArtifactError, match="found none"):
        artifacts.installable_wheel(dist)


TARGET_TAGS = {
    "x86_64-unknown-linux-gnu": LINUX,
    "aarch64-unknown-linux-gnu": "cp310-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64",
    "x86_64-unknown-linux-musl": "cp310-abi3-musllinux_1_2_x86_64",
    "aarch64-unknown-linux-musl": "cp310-abi3-musllinux_1_2_aarch64",
    "x86_64-apple-darwin": "cp310-abi3-macosx_10_12_x86_64",
    "aarch64-apple-darwin": "cp310-abi3-macosx_11_0_arm64",
    "x86_64-pc-windows-msvc": "cp310-abi3-win_amd64",
    PURE: PURE,
}


def test_every_target_in_the_registry_has_a_known_tag() -> None:
    targets = [w["target"] for r in REGISTRY["recipes"].values() for w in r["wheels"]]
    assert sorted(targets) == sorted(TARGET_TAGS)


@pytest.mark.parametrize("target", TARGET_TAGS)
def test_a_wheel_is_accepted_for_its_own_target_only(dist: Path, target: str) -> None:
    write_wheel(dist, tag=TARGET_TAGS[target])
    accepted = [other for other in TARGET_TAGS if artifacts.wheel_problems(dist, other) == []]
    assert accepted == [target]


@pytest.mark.parametrize(
    ("rust", "container_rust", "problem"),
    [
        ("1.98.0", "rustc 1.98.0 (88d9e12ae 2026-08-18)", None),
        ("1.98.0", "rustc 1.98.01 (x)", "used rustc 1.98.01 (x), but line 10.x pins Rust 1.98.0"),
        ("1.98.0", None, "used no rustc, but line 10.x pins Rust 1.98.0"),
        (None, None, None),
    ],
    ids=["pinned", "other", "none", "pure"],
)
def test_the_build_must_have_used_the_pinned_toolchain(
    tmp_path: Path, dist: Path, rust: str | None, container_rust: str | None, problem: str | None
) -> None:
    write_wheel(dist)
    versions = tmp_path / "versions"
    versions.mkdir()
    if container_rust:
        (versions / "rustc").write_text(container_rust + "\n")
    current = plan(rust=rust)
    record = artifacts.tools_record(current, "wheel x", dist, versions, None)
    assert record["tools"]["build_backend"] == "hatchling 1.29.0"
    assert record["tools"].get("rustc") == container_rust
    expected = [f"wheel x {problem}"] if problem else []
    assert artifacts.toolchain_problems(current, record) == expected


def test_collect_writes_digests_that_sha256sum_accepts(
    dist: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_wheel(dist)
    write_sdist(dist)
    sums = tmp_path / "SHA256SUMS"
    monkeypatch.setenv("PLAN", json.dumps(plan()))
    arguments = ["collect", "--dist", str(dist), "--version", "10.3.1", "--sums", str(sums)]
    assert artifacts.main(arguments) == 0
    assert [line.split("  ")[1] for line in sums.read_text().splitlines()] == [
        "pinecone-10.3.1-py3-none-any.whl",
        "pinecone-10.3.1.tar.gz",
    ]
    if shutil.which("shasum"):
        command = ["shasum", "-a", "256", "--check", str(sums)]
        subprocess.run(command, cwd=dist, check=True, capture_output=True)  # noqa: S603


def test_collect_refuses_an_incomplete_or_mixed_set(
    dist: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_wheel(dist, version="10.3.10")
    (dist / "notes.txt").write_text("")
    sums = tmp_path / "SHA256SUMS"
    monkeypatch.setenv("PLAN", json.dumps(plan()))
    arguments = ["collect", "--dist", str(dist), "--version", "10.3.1", "--sums", str(sums)]
    assert artifacts.main(arguments) == 1
    assert not sums.exists()
    wheel = "pinecone-10.3.10-py3-none-any.whl"
    assert capsys.readouterr().err.splitlines() == [
        "::error::unexpected file notes.txt",
        "::error::expected 1 wheels and 1 sdist, found 1 and 0",
        f"::error::{wheel} has version 10.3.10 in its name, not 10.3.1",
        f"::error::{wheel} has version 10.3.10 in its metadata, not 10.3.1",
    ]


TEXT = WORKFLOW.read_text()
JOBS: dict[str, Any] = yaml.safe_load(TEXT)["jobs"]


def step_named(job: str, name: str) -> dict[str, Any]:
    (step,) = [step for step in JOBS[job]["steps"] if step.get("name") == name]
    return dict(step)


def test_maturin_builds_with_the_pinned_toolchain_and_the_committed_lock() -> None:
    build = step_named("wheels", "Build wheel (maturin)")["with"]
    assert build["rust-toolchain"] == "${{ fromJSON(inputs.plan).rust }}"
    assert "--locked" in build["args"].split()
    assert build["target"] == "${{ matrix.wheel.target }}"
    sdist = step_named("sdist", "Build sdist (maturin)")["with"]
    assert sdist["rust-toolchain"] == "${{ fromJSON(inputs.plan).rust }}"
    names = [step.get("name") for step in JOBS["sdist"]["steps"]]
    assert names.index("Check that the build changed no file") > names.index(
        "Build sdist (maturin)"
    )


def test_the_registry_alone_decides_the_matrix() -> None:
    job = JOBS["wheels"]
    assert job["strategy"]["matrix"] == {"wheel": "${{ fromJSON(inputs.plan).recipe.wheels }}"}
    assert job["runs-on"] == "${{ matrix.wheel.runner }}"


def test_only_the_line_source_and_the_release_scripts_are_checked_out() -> None:
    for name, job in JOBS.items():
        checkouts = [s["with"] for s in job["steps"] if "actions/checkout" in s.get("uses", "")]
        assert all(c["persist-credentials"] is False for c in checkouts), name
        tools = checkouts.pop()
        assert tools["ref"] == "${{ github.sha }}", name
        assert tools["sparse-checkout"] == "scripts/release", name
        assert [c["ref"] for c in checkouts] == ["${{ inputs.sha }}"] * (
            name in {"wheels", "sdist"}
        )


def test_the_release_scripts_arrive_after_the_build() -> None:
    for name in ("wheels", "sdist"):
        steps = [step.get("name", "") for step in JOBS[name]["steps"]]
        last_build = max(i for i, step in enumerate(steps) if step.startswith("Build "))
        assert steps.index("Check out the release scripts") > last_build


def test_the_complete_set_waits_for_every_check() -> None:
    assert sorted(JOBS["collect"]["needs"]) == sorted(set(JOBS) - {"collect"})


def test_expressions_never_reach_a_script() -> None:
    steps = [step for job in JOBS.values() for step in job["steps"]]
    scripts = [step.get("run", "") for step in steps]
    scripts += [step.get("with", {}).get("before-script-linux", "") for step in steps]
    assert [script for script in scripts if "${{" in script] == []


def test_actions_are_pinned_to_a_commit() -> None:
    used = [step["uses"] for job in JOBS.values() for step in job["steps"] if "uses" in step]
    assert [uses for uses in used if not re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", uses)] == []


@pytest.mark.parametrize("line", REGISTRY["lines"])
def test_every_plan_field_the_workflow_reads_exists(line: str) -> None:
    settings = lines.line_settings(REGISTRY, line)
    paths = re.findall(r"fromJSON\(inputs\.plan\)\.([\w.]+)", TEXT)
    paths += re.findall(r"jq -r '?\.([\w.]+)", TEXT)
    assert {"recipe.backend", "python", "import_check", "build_constraints"} <= set(paths)
    for path in paths:
        value = settings
        for key in path.split("."):
            assert key in value, path
            value = value[key]
    for key in set(re.findall(r"matrix\.wheel\.(\w+)", TEXT)) - {"manylinux"}:
        assert all(key in wheel for wheel in settings["recipe"]["wheels"]), key


def test_the_protoc_digests_are_for_the_version_in_the_registry() -> None:
    protoc = {r["protoc"] for r in REGISTRY["recipes"].values() if "protoc" in r}
    assert protoc == {"28.3"}, "update the digests in _line-build.yml together with the version"
