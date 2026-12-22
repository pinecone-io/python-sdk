#!/usr/bin/env python3
"""Check and describe the files built for a release line.

Every command reads the plan that ``lines.py plan`` printed from the ``PLAN``
environment variable, and the built files from ``--dist``.

    artifacts.py check-wheel --dist dist --target x86_64-apple-darwin
        Require exactly one wheel, tagged for the target it was built for.

    artifacts.py check-forbidden --dist dist
        Refuse a package the line forbids: declared by any wheel or sdist,
        imported anywhere in a wheel's code, or installed along with the wheel.

    artifacts.py check-install --dist dist --version 10.3.1
        Install the wheel with only its declared dependencies on each of the
        line's Pythons, and run its import check.

    artifacts.py record-tools --job NAME --out FILE [--dist dist] [--versions DIR]
        Write the versions of the tools the job used as JSON.

    artifacts.py collect --dist dist --version 10.3.1 --sums SHA256SUMS
        Require the complete set of files, then write their SHA-256 digests.

Needs Python 3.11 or newer and only the standard library. The commands that
install a wheel also need ``uv``.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Iterator
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from typing import Any

SMOKE_WHEEL = Path(__file__).resolve().with_name("smoke_wheel.py")

PLATFORM_PREFIXES = {
    "unknown-linux-gnu": "manylinux",
    "unknown-linux-musl": "musllinux",
    "apple-darwin": "macosx",
    "pc-windows-msvc": "win",
}
PLATFORM_ARCHITECTURES = {
    ("apple-darwin", "aarch64"): "arm64",
    ("pc-windows-msvc", "x86_64"): "amd64",
}
RECORDED_TOOLS = ("rustc", "maturin", "protoc", "uv")

Table = dict[str, Any]


class ArtifactError(Exception):
    """The built files can't be read or installed at all."""


def run(*argv: str, cwd: Path | None = None) -> str:
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ArtifactError(f"{' '.join(argv[:3])} failed: {result.stderr or result.stdout}")
    return result.stdout


def normalized(name: str) -> str:
    """A distribution name as PyPI compares it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def wheels_in(dist: Path) -> list[Path]:
    return sorted(dist.glob("*.whl"))


def sdists_in(dist: Path) -> list[Path]:
    return sorted(dist.glob("*.tar.gz"))


def platform_tag(wheel: Path) -> str:
    return wheel.stem.rsplit("-", 1)[1]


def only_wheel(wheels: list[Path], what: str) -> Path:
    if len(wheels) != 1:
        names = ", ".join(wheel.name for wheel in wheels) or "none"
        raise ArtifactError(f"expected exactly one {what}, found {names}")
    return wheels[0]


def installable_wheel(dist: Path) -> Path:
    """The wheel a Linux x86_64 machine with glibc installs."""
    fitting = [
        wheel
        for wheel in wheels_in(dist)
        if platform_tag(wheel) == "any" or re.fullmatch(r"manylinux.*_x86_64", platform_tag(wheel))
    ]
    return only_wheel(fitting, "wheel that installs on Linux x86_64")


def metadata(artifact: Path) -> Any:
    """The core metadata of a wheel or an sdist."""
    if artifact.suffix == ".whl":
        with zipfile.ZipFile(artifact) as archive:
            names = [n for n in archive.namelist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", n)]
            contents = [archive.read(name) for name in names]
    else:
        with tarfile.open(artifact) as tar:
            members = [m for m in tar.getmembers() if re.fullmatch(r"[^/]+/PKG-INFO", m.name)]
            contents = [file.read() for m in members if (file := tar.extractfile(m))]
    if len(contents) != 1:
        raise ArtifactError(f"{artifact.name} has {len(contents)} metadata files, expected one")
    return BytesHeaderParser().parsebytes(contents[0])


def declared_dependencies(artifact: Path) -> dict[str, str]:
    """Every requirement the package declares, extras included, by distribution name."""
    declared = {}
    for requirement in metadata(artifact).get_all("Requires-Dist", []):
        match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
        if match is None:
            raise ArtifactError(f"{artifact.name} declares an unreadable dependency: {requirement}")
        declared[normalized(match[1])] = requirement
    return declared


def imported_packages(source: bytes, path: str) -> Iterator[tuple[str, int]]:
    """Top-level packages imported anywhere in ``source``, inside functions included."""
    try:
        tree = ast.parse(source, path)
    except SyntaxError as exc:
        raise ArtifactError(f"can't parse {path}: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0], node.lineno


def installed_packages(python: Path) -> set[str]:
    listed = json.loads(run("uv", "pip", "list", "--python", str(python), "--format", "json"))
    return {normalized(package["name"]) for package in listed}


def install(wheel: Path, version: str, directory: Path) -> Path:
    """A new environment's Python, with ``wheel`` and only its declared dependencies installed."""
    environment = directory / f"python{version}"
    run("uv", "venv", "--quiet", "--python", version, str(environment))
    python = environment / "bin" / "python"
    run("uv", "pip", "install", "--quiet", "--python", str(python), str(wheel))
    return python


def forbidden_problems(plan: Table, dist: Path) -> list[str]:
    forbidden = {normalized(name) for name in plan["forbid"]}
    if not forbidden:
        return []
    wheels = wheels_in(dist)
    if not wheels:
        raise ArtifactError(f"no wheels in {dist}")
    problems = [
        f"{artifact.name} declares the forbidden package {name}: Requires-Dist: {requirement}"
        for artifact in [*wheels, *sdists_in(dist)]
        for name, requirement in declared_dependencies(artifact).items()
        if name in forbidden
    ]
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            for path in sorted(archive.namelist()):
                if PurePosixPath(path).suffix != ".py":
                    continue
                problems += [
                    f"{wheel.name} imports the forbidden package {package}: {path}:{line}"
                    for package, line in imported_packages(archive.read(path), path)
                    if normalized(package) in forbidden
                ]
    with tempfile.TemporaryDirectory() as directory:
        for version in plan["python"]:
            python = install(installable_wheel(dist), version, Path(directory))
            problems += [
                f"installing the wheel on Python {version} brings in the forbidden package {name}"
                for name in sorted(forbidden & installed_packages(python))
            ]
    return problems


def install_problems(plan: Table, dist: Path, version: str) -> list[str]:
    wheel = installable_wheel(dist)
    flags = ["--native"] if plan["recipe"]["backend"] == "maturin" else []
    problems = []
    with tempfile.TemporaryDirectory() as directory:
        for python_version in plan["python"]:
            python = install(wheel, python_version, Path(directory))
            command = [str(python), "-I", str(SMOKE_WHEEL), version, plan["import_check"], *flags]
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True, check=False
            )
            print(result.stdout, end="")
            if result.returncode != 0:
                print(result.stderr, end="", file=sys.stderr)
                problems.append(f"{wheel.name} fails its import check on Python {python_version}")
    return problems


def wheel_problems(dist: Path, target: str) -> list[str]:
    wheel = only_wheel(wheels_in(dist), f"wheel for {target}")
    if target == "py3-none-any":
        return (
            [] if wheel.stem.endswith(f"-{target}") else [f"{wheel.name} is not a {target} wheel"]
        )
    architecture, _, system = target.partition("-")
    prefix = PLATFORM_PREFIXES[system]
    suffix = PLATFORM_ARCHITECTURES.get((system, architecture), architecture)
    tag = platform_tag(wheel)
    if tag.startswith(prefix) and tag.endswith(f"_{suffix}"):
        return []
    return [f"{wheel.name} is not tagged for {target}"]


def tool_version(tool: str, versions: Path | None) -> str | None:
    """What a build container wrote about itself, or else what this machine has."""
    if versions and versions.is_dir():
        recorded = versions / tool
        return recorded.read_text().strip() if recorded.is_file() else None
    executable = shutil.which(tool)
    return run(executable, "--version").strip() if executable else None


def build_backend(dist: Path | None) -> str | None:
    """The build backend, by its own account in the wheel."""
    for wheel in wheels_in(dist) if dist else []:
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                if re.fullmatch(r"[^/]+\.dist-info/WHEEL", name):
                    return str(BytesHeaderParser().parsebytes(archive.read(name))["Generator"])
    return None


def containers_since(moment: str) -> list[Table]:
    """The images of the containers started since ``moment``, a Unix time, with their digests."""
    window = ["--since", moment, "--until", str(int(time.time()))]
    created = ["--filter", "type=container", "--filter", "event=create"]
    image_name = "{{.Actor.Attributes.image}}"
    events = run("docker", "events", *window, *created, "--format", image_name)
    images = []
    for image in sorted(set(events.split())):
        digests = run("docker", "image", "inspect", "--format", "{{json .RepoDigests}}", image)
        images.append({"image": image, "digests": json.loads(digests)})
    return images


def tools_record(
    plan: Table, job: str, dist: Path | None, versions: Path | None, containers: str | None
) -> Table:
    found = {tool: tool_version(tool, versions) for tool in RECORDED_TOOLS}
    found["build_backend"] = build_backend(dist)
    return {
        "job": job,
        "line": plan["line"],
        "tools": {name: version for name, version in found.items() if version},
        "containers": containers_since(containers) if containers else [],
        "runner": {
            "os": os.environ.get("RUNNER_OS"),
            "architecture": os.environ.get("RUNNER_ARCH"),
            "image": os.environ.get("ImageOS"),  # noqa: SIM112
            "image_version": os.environ.get("ImageVersion"),  # noqa: SIM112
        },
    }


def toolchain_problems(plan: Table, record: Table) -> list[str]:
    rust, found = plan["rust"], record["tools"].get("rustc", "no rustc")
    if rust and not found.startswith(f"rustc {rust} "):
        return [f"{record['job']} used {found}, but line {plan['line']} pins Rust {rust}"]
    return []


def collection_problems(plan: Table, dist: Path, version: str) -> list[str]:
    files = sorted(dist.iterdir())
    wheels, sdists = wheels_in(dist), sdists_in(dist)
    problems = [f"unexpected file {f.name}" for f in files if f not in [*wheels, *sdists]]
    expected_wheels, expected_sdists = len(plan["recipe"]["wheels"]), int(plan["recipe"]["sdist"])
    if (len(wheels), len(sdists)) != (expected_wheels, expected_sdists):
        problems.append(
            f"expected {expected_wheels} wheels and {expected_sdists} sdist, "
            f"found {len(wheels)} and {len(sdists)}"
        )
    named = {wheel: wheel.name.split("-")[1] for wheel in wheels}
    named |= {s: s.name.removesuffix(".tar.gz").rpartition("-")[2] for s in sdists}
    for artifact, name_version in named.items():
        for where, found in {
            "name": name_version,
            "metadata": metadata(artifact)["Version"],
        }.items():
            if found != version:
                problems.append(
                    f"{artifact.name} has version {found} in its {where}, not {version}"
                )
    return problems


def digests(dist: Path) -> str:
    """The digest of every file, in the format ``sha256sum --check`` reads."""
    return "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(dist.iterdir())
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    check_wheel = commands.add_parser("check-wheel", help="check the platform a wheel is for")
    check_wheel.add_argument("--dist", type=Path, required=True)
    check_wheel.add_argument("--target", required=True)

    check_forbidden = commands.add_parser("check-forbidden", help="refuse forbidden packages")
    check_forbidden.add_argument("--dist", type=Path, required=True)

    check_install = commands.add_parser("check-install", help="install the wheel on every Python")
    check_install.add_argument("--dist", type=Path, required=True)
    check_install.add_argument("--version", required=True)

    record = commands.add_parser("record-tools", help="write the tool versions a job used")
    record.add_argument("--job", required=True)
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--dist", type=Path, help="read the build backend from the wheel in here")
    record.add_argument("--versions", type=Path, help="versions a build container wrote, if it did")
    record.add_argument("--containers-since", help="Unix time to list started containers from")

    collect = commands.add_parser("collect", help="check the complete set and write its digests")
    collect.add_argument("--dist", type=Path, required=True)
    collect.add_argument("--version", required=True)
    collect.add_argument("--sums", type=Path, required=True)
    return parser


def problems_for(args: argparse.Namespace, plan: Table) -> list[str]:
    if args.command == "check-wheel":
        return wheel_problems(args.dist, args.target)
    if args.command == "check-forbidden":
        return forbidden_problems(plan, args.dist)
    if args.command == "check-install":
        return install_problems(plan, args.dist, args.version)
    if args.command == "record-tools":
        record = tools_record(plan, args.job, args.dist, args.versions, args.containers_since)
        args.out.write_text(json.dumps(record, indent=2) + "\n")
        print(args.out.read_text(), end="")
        return toolchain_problems(plan, record)
    problems = collection_problems(plan, args.dist, args.version)
    if not problems:
        args.sums.write_text(digests(args.dist))
        print(args.sums.read_text(), end="")
    return problems


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        problems = problems_for(args, json.loads(os.environ["PLAN"]))
    except ArtifactError as exc:
        problems = [" ".join(str(exc).split())]
    for problem in problems:
        print(f"::error::{problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
