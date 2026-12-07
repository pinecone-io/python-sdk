#!/usr/bin/env python3
"""Run Vale over the public docstrings in ``pinecone/``.

Vale lints prose files, not Python, so this extracts each public docstring into
one reStructuredText file per module, runs Vale over those files with
``.vale/doc-comments.ini``, and reports every alert at its ``file:line:col`` in the source.

Public means a module, class, function or method whose own name has no leading
underscore (``__init__`` counts as public), reached only through public
classes. In a private module (any path part with a leading underscore, such as
``pinecone/_internal/``), only the names that ``pinecone/__init__.py`` exports
from it through ``_LAZY_IMPORTS`` count. ``pinecone/core/openapi/`` is generated
and skipped.

To silence a rule for one docstring, put ``# docs-lint: allow ServerLimits`` (a
comma-separated list of rule names, with or without a style prefix such as ``SDKDocs.``) on
the ``def`` or ``class`` line, a decorator line, or the line directly above them.

Needs ``vale`` on PATH, the shared styles downloaded by ``vale sync``, and nothing
outside the standard library. Exits 1 if any error-level alert remains, 2 if Vale
could not run.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "pinecone"
GENERATED = (PACKAGE / "core" / "openapi",)
CONFIG = REPO_ROOT / ".vale" / "doc-comments.ini"

# Lines under these headers are field descriptions or examples, not prose paragraphs.
_SECTION = re.compile(
    r"^(Args|Arguments|Parameters|Keyword Args|Keyword Arguments|Other Parameters|"
    r"Returns|Return|Yields|Yield|Raises|Warns|Attributes|Example|Examples):\s*$"
)

# Vale can't place these alerts precisely in a multi-docstring .rst file: a
# match that contains inline code is masked and falls back to line 1. They run
# on one file per docstring instead, so each alert lands in the right docstring.
PARAGRAPH_RULE = "SDKProse.ParagraphLength"
SENTENCE_RULE = "SDKProse.SentenceLength"
SHAPE_RULES = (PARAGRAPH_RULE, SENTENCE_RULE)

_ALLOW = re.compile(r"#\s*docs-lint:\s*allow\s+([\w.,\s]+)")
_PREFIX = re.compile(r"[rRuUbBfF]*(\"\"\"|'''|\"|')")


@dataclass
class Segment:
    """One docstring's place in the extracted file and in the source."""

    out_line: int
    src_line: int
    lines: int
    first_col: int
    indent: int
    allowed: frozenset[str] = field(default_factory=frozenset)
    section_lines: frozenset[int] = field(default_factory=frozenset)


@dataclass
class Extracted:
    source: Path
    text: str
    segments: list[Segment]


def _is_public(name: str) -> bool:
    return name == "__init__" or not name.startswith("_")


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _module_is_public(module: str) -> bool:
    return not any(part.startswith("_") for part in module.split("."))


def lazy_exports(init: Path = PACKAGE / "__init__.py") -> dict[str, set[str]]:
    """Module -> names that ``_LAZY_IMPORTS`` in ``pinecone/__init__.py`` exports."""
    tree = ast.parse(init.read_text(encoding="utf-8"))
    exports: dict[str, set[str]] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_LAZY_IMPORTS"
            and isinstance(node.value, ast.Dict)
        ):
            for value in node.value.values:
                module, attr = ast.literal_eval(value)
                exports.setdefault(module, set()).add(attr)
    return exports


def _allowed_rules(src_lines: list[str], first: int, last: int) -> frozenset[str]:
    """Rules named by ``docs-lint: allow`` comments on lines first..last (1-based)."""
    rules: set[str] = set()
    for line in src_lines[max(first - 1, 0) : last]:
        match = _ALLOW.search(line)
        if match:
            for name in re.split(r"[,\s]+", match.group(1).strip()):
                if name:
                    rules.add(name)
    return frozenset(rules)


def _is_allowed(check: str, allowed: frozenset[str]) -> bool:
    """Whether an allow comment names ``check``, as ``Style.Rule`` or as ``Rule``."""
    return check in allowed or check.rsplit(".", 1)[-1] in allowed


def _docstring_node(body: list[ast.stmt]) -> ast.Constant | None:
    if not body or not isinstance(body[0], ast.Expr):
        return None
    value = body[0].value
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value
    return None


def _split(raw: str) -> tuple[list[str], int]:
    """Dedent a raw docstring like inspect.cleandoc, keeping every line.

    Lines are kept one-to-one with the source so a line number in the output
    maps straight back. Returns the lines and the indent removed from lines 2+.
    """
    lines = raw.expandtabs().split("\n")
    rest = [ln for ln in lines[1:] if ln.strip()]
    indent = min((len(ln) - len(ln.lstrip()) for ln in rest), default=0)
    out = [lines[0].lstrip()] + [ln[indent:] for ln in lines[1:]]
    return [ln.rstrip() for ln in out], indent


def _section_lines(lines: list[str]) -> frozenset[int]:
    """Offsets of the lines inside Google-style sections such as ``Args:``."""
    inside: set[int] = set()
    header_indent: int | None = None
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip())
        if header_indent is not None and line.strip() and indent <= header_indent:
            header_indent = None
        if header_indent is not None:
            inside.add(i)
        elif _SECTION.match(line.strip()) and line.rstrip().endswith(":"):
            header_indent = indent
            inside.add(i)
    return frozenset(inside)


def _targets(tree: ast.Module, exported: set[str] | None) -> list[tuple[ast.AST, int]]:
    """(node, first line of its header) for every public docstring owner.

    ``exported`` is None for a public module; for a private one it names the
    top-level definitions to include.
    """
    found: list[tuple[ast.AST, int]] = []
    if exported is None:
        found.append((tree, 1))

    def visit(body: list[ast.stmt], top: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not _is_public(node.name):
                    continue
                if top and exported is not None and node.name not in exported:
                    continue
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])
                found.append((node, start))
                if isinstance(node, ast.ClassDef):
                    visit(node.body, top=False)

    visit(tree.body, top=True)
    return found


def extract(
    path: Path,
    exports: dict[str, set[str]] | None = None,
    root: Path = PACKAGE.parent,
) -> Extracted | None:
    """Pull every public docstring out of one source file.

    ``root`` is the directory that holds the top-level package, so the module
    name of ``root/pinecone/_client.py`` is ``pinecone._client``.
    """
    module = _module_name(path, root)
    exported = None if _module_is_public(module) else (exports or {}).get(module, set())
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    src_lines = source.splitlines()
    chunks: list[str] = []
    segments: list[Segment] = []
    out_line = 1
    for node, header in _targets(tree, exported):
        doc = _docstring_node(node.body)  # type: ignore[attr-defined]
        if doc is None or not isinstance(doc.value, str) or not doc.value.strip():
            continue
        raw = doc.value
        lines, indent = _split(raw)
        quote = _PREFIX.match(src_lines[doc.lineno - 1], doc.col_offset)
        first_col = quote.end() if quote else doc.col_offset
        head = raw.split("\n")[0]
        lead = len(head) - len(head.lstrip())
        if doc.end_lineno is not None and doc.end_lineno - doc.lineno + 1 != len(lines):
            # Escaped newlines or line continuations: line numbers would drift,
            # so point every alert in this docstring at its first line.
            lines = [" ".join(ln for ln in lines)]
        allowed = _allowed_rules(src_lines, header - 1, doc.lineno - 1)
        segments.append(
            Segment(
                out_line,
                doc.lineno,
                len(lines),
                first_col + lead,
                indent,
                allowed,
                _section_lines(lines),
            )
        )
        chunks.append("\n".join(lines))
        # An empty rst comment ends any indented block the docstring left open.
        chunks.append("\n..\n")
        out_line += len(lines) + 3
    if not segments:
        return None
    return Extracted(path, "\n".join(chunks) + "\n", segments)


def source_files(package: Path = PACKAGE) -> list[Path]:
    return sorted(
        p for p in package.rglob("*.py") if not any(p.is_relative_to(g) for g in GENERATED)
    )


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


@dataclass
class Alert:
    path: str
    line: int
    col: int
    severity: str
    check: str
    message: str


def map_alerts(
    vale_json: dict[str, list[dict[str, object]]],
    files: dict[str, Extracted],
) -> list[Alert]:
    """Turn Vale's alerts on extracted files into alerts on the source files."""
    alerts: list[Alert] = []
    for out_path, items in vale_json.items():
        extracted = files.get(str(Path(out_path).resolve()))
        if extracted is None:
            continue
        rel = _display(extracted.source)
        for item in items:
            line = int(item["Line"])  # type: ignore[call-overload]
            span = item.get("Span") or [1, 1]
            col = int(span[0])  # type: ignore[index]
            seg = next(
                (s for s in extracted.segments if s.out_line <= line < s.out_line + s.lines),
                None,
            )
            if seg is None:
                continue
            check = str(item["Check"])
            offset = line - seg.out_line
            if _is_allowed(check, seg.allowed):
                continue
            src_col = col + (seg.first_col if offset == 0 else seg.indent)
            alerts.append(
                Alert(
                    rel,
                    seg.src_line + offset,
                    src_col,
                    str(item["Severity"]),
                    check,
                    str(item["Message"]),
                )
            )
    alerts.sort(key=lambda a: (a.path, a.line, a.col))
    return alerts


def write_tree(files: list[Path], out_dir: Path) -> dict[str, Extracted]:
    written: dict[str, Extracted] = {}
    exports = lazy_exports()
    for path in files:
        extracted = extract(path, exports)
        if extracted is None:
            continue
        rel = Path(_display(path))
        if rel.is_absolute():
            rel = rel.relative_to(rel.anchor)
        target = out_dir / rel.with_suffix(".rst")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(extracted.text, encoding="utf-8")
        written[str(target.resolve())] = extracted
    return written


def _segment_lines(extracted: Extracted, seg: Segment) -> list[str]:
    lines = extracted.text.split("\n")
    return lines[seg.out_line - 1 : seg.out_line - 1 + seg.lines]


def write_segments(
    written: dict[str, Extracted], out_dir: Path
) -> dict[str, tuple[Extracted, Segment]]:
    """Write one file per docstring for the shape rules.

    ``paragraph/`` blanks the lines under ``Args:``-style headers (keeping the
    line count) so field descriptions aren't counted as paragraphs;
    ``sentence/`` keeps every line.
    """
    files: dict[str, tuple[Extracted, Segment]] = {}
    n = 0
    for extracted in written.values():
        for seg in extracted.segments:
            n += 1
            lines = _segment_lines(extracted, seg)
            blanked = ["" if i in seg.section_lines else ln for i, ln in enumerate(lines)]
            for sub, body in (("paragraph", blanked), ("sentence", lines)):
                target = out_dir / sub / f"{n:05d}.rst"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("\n".join(body) + "\n", encoding="utf-8")
                files[str(target.resolve())] = (extracted, seg)
    return files


def map_shape_alerts(
    vale_json: dict[str, list[dict[str, object]]],
    files: dict[str, tuple[Extracted, Segment]],
) -> list[Alert]:
    """Map alerts from per-docstring files back to the source.

    Vale's line is trusted only when the first word of the match is on it;
    otherwise the alert points at the docstring's first line.
    """
    alerts: list[Alert] = []
    for out_path, items in vale_json.items():
        entry = files.get(str(Path(out_path).resolve()))
        if entry is None:
            continue
        extracted, seg = entry
        lines = _segment_lines(extracted, seg)
        for item in items:
            check = str(item["Check"])
            if _is_allowed(check, seg.allowed):
                continue
            offset = int(item["Line"]) - 1  # type: ignore[call-overload]
            span = item.get("Span") or [1, 1]
            col = int(span[0])  # type: ignore[index]
            words = re.findall(r"[A-Za-z0-9_]{2,}", str(item.get("Match", "")))
            if not (0 <= offset < len(lines) and words and words[0] in lines[offset]):
                offset, col = 0, 1
            src_col = col + (seg.first_col if offset == 0 else seg.indent)
            alerts.append(
                Alert(
                    _display(extracted.source),
                    seg.src_line + offset,
                    src_col,
                    str(item["Severity"]),
                    check,
                    str(item["Message"]),
                )
            )
    return alerts


def run_vale(
    out_dir: Path, min_level: str, vale_filter: str | None = None
) -> dict[str, list[dict[str, object]]]:
    cmd = [
        "vale",
        f"--config={CONFIG}",
        "--output=JSON",
        f"--minAlertLevel={min_level}",
    ]
    if vale_filter:
        cmd.append(f"--filter={vale_filter}")
    cmd.append(str(out_dir))
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    try:
        result = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        result = None
    if (
        proc.returncode not in (0, 1)
        or not isinstance(result, dict)
        or not all(isinstance(v, list) for v in result.values())
    ):
        sys.stderr.write(f"lint_docstrings: vale failed (exit {proc.returncode})\n")
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(2)
    return result


def report(alerts: list[Alert]) -> None:
    github = os.environ.get("GITHUB_ACTIONS") == "true"
    for a in alerts:
        print(f"{a.path}:{a.line}:{a.col}: {a.severity} {a.check} {a.message}")
        if github and a.severity in ("error", "warning"):
            print(
                f"::{a.severity} file={a.path},line={a.line},col={a.col},"
                f"title={a.check}::{a.message}"
            )
    counts = Counter((a.check, a.severity) for a in alerts)
    if counts:
        print()
    for (check, severity), n in sorted(counts.items()):
        print(f"{n:5d}  {severity:10s} {check}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--min-alert-level",
        default="warning",
        choices=["suggestion", "warning", "error"],
    )
    parser.add_argument(
        "--keep",
        type=Path,
        help="write the extracted .rst files here and keep them (for debugging)",
    )
    parser.add_argument("paths", nargs="*", type=Path, help="source files (default: pinecone/)")
    args = parser.parse_args(argv)

    if shutil.which("vale") is None:
        print("lint_docstrings: vale not on PATH. Install it: https://vale.sh", file=sys.stderr)
        return 2

    files = [p.resolve() for p in args.paths] or source_files()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = args.keep.resolve() if args.keep else Path(tmp)
        level = args.min_alert_level
        names = ", ".join(f'"{r}"' for r in SHAPE_RULES)
        written = write_tree(files, out_dir / "modules")
        alerts = map_alerts(
            run_vale(out_dir / "modules", level, f".Name not in [{names}]"), written
        )
        segments = write_segments(written, out_dir / "docstrings")
        shape_dir = out_dir / "docstrings"
        alerts += map_shape_alerts(
            run_vale(shape_dir / "paragraph", level, f'.Name == "{PARAGRAPH_RULE}"'), segments
        )
        alerts += map_shape_alerts(
            run_vale(shape_dir / "sentence", level, f'.Name == "{SENTENCE_RULE}"'), segments
        )
        alerts.sort(key=lambda a: (a.path, a.line, a.col))
    report(alerts)
    return 1 if any(a.severity == "error" for a in alerts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
