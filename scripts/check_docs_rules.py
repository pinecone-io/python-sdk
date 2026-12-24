#!/usr/bin/env python3
"""Fail when docs markup reaches the published page as raw text.

reStructuredText can't nest inline markup, so code or a role inside bold text is
published as literal backticks, and Sphinx builds it without a warning. Only the
built HTML shows the mistake.

A lone ``**`` is not reported, because ``**kwargs`` and ``2**53`` are ordinary text.

Exits 1 if any markup leaked, and 2 if the build holds no documentation pages.
``--self-test`` needs no build: it proves each rule still catches its planted defect.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = REPO_ROOT / "docs" / "_build" / "html"
VIEWCODE_DIR = "_modules/"

CODE = "\ufffc"
"""Stands in for one inline code element in ``Block.text``, so no rule reads its content."""

CONTEXT_CHARS = 60

_CODE_TAGS = frozenset({"code", "kbd", "pre", "samp", "script", "style", "tt"})
_INLINE_TAGS = frozenset(
    {"a", "abbr", "b", "cite", "em", "i", "mark", "q", "s", "small", "span", "strong", "sub", "sup"}
)
_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_SMART_PUNCTUATION = str.maketrans(
    {
        "\N{LEFT DOUBLE QUOTATION MARK}": '"',
        "\N{RIGHT DOUBLE QUOTATION MARK}": '"',
        "\N{LEFT SINGLE QUOTATION MARK}": "'",
        "\N{RIGHT SINGLE QUOTATION MARK}": "'",
        "\N{EN DASH}": "--",
        "\N{EM DASH}": "---",
        "\N{HORIZONTAL ELLIPSIS}": "...",
    }
)


class NoPagesError(Exception):
    """The scan found no documentation pages, so a pass would mean nothing."""


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    fix: str
    planted: str


RULES = (
    Rule(
        name="raw-role",
        pattern=re.compile(
            rf"(?<![\w:])(?::[a-zA-Z][\w.+-]*(?::[\w.+-]+)*:|\{{[a-zA-Z][\w:.+-]*\}})"
            rf"(?:`[^`]*`|{CODE})"
        ),
        fix="Move the role out of the bold or italic text around it, because markup can't nest. "
        "In a Markdown page, write {py:meth}`name` instead of :meth:`name`.",
        planted="<p><strong>Call :meth:`create &lt;Indexes.create&gt;` first</strong>.</p>",
    ),
    Rule(
        name="raw-directive",
        pattern=re.compile(r"(?<!\S)(?:\.\.[ \t]+[\w:+-]+::|:{3,}[ \t]*\{[\w:+-]+\})"),
        fix="Put the directive on its own line with a blank line above it. "
        "In a Markdown page, write it as a ```{name} fence.",
        planted="<p>Creates an index.\n.. note:: This blocks until the index is ready.</p>",
    ),
    Rule(
        name="raw-backticks",
        pattern=re.compile(r"``(?:[^`]+``)?"),
        fix="Move the code out of the bold or italic text around it, because markup can't nest.",
        planted="<p><strong>Read the identifier as ``doc.id``.</strong></p>",
    ),
    Rule(
        name="raw-bold",
        pattern=re.compile(r"(?<![\w*])\*\*(?=[^\s*])[^*]*(?<=[^\s*])\*\*(?![\w*])"),
        fix="Leave no space inside the ** markers, and put a space or punctuation outside them.",
        planted="<p>Upserts are **not immediately visible** to a search.</p>",
    ),
)

CLEAN_BODY = """\
<dl><dt class="sig" id="clean.configure">configure(<em>**kwargs</em>, sep='``')
<a href="_modules/clean.html#configure">[source]</a></dt>
<dd><p>Integers above 2**53 lose precision, and 2**63 is rejected.
Pass <code>``x``</code>, <strong>bold text</strong> or **kwargs at 10:30:15.</p>
<pre>.. note:: :meth:`create` and **bold**</pre></dd></dl>"""


@dataclass
class Block:
    anchor: str
    definition: str
    text: str = ""
    code: list[str] = field(default_factory=list)
    breaks: list[int] = field(default_factory=lambda: [0])

    def display(self, start: int, end: int) -> str:
        """``text[start:end]`` on one line, with the inline code put back."""
        contents = iter(self.code[self.text.count(CODE, 0, start) :])
        shown = re.sub(CODE, lambda _: f"`{next(contents)}`", self.text[start:end])
        return " ".join(shown.split())

    def excerpt(self, start: int, end: int) -> str:
        left, right = max(0, start - CONTEXT_CHARS), min(len(self.text), end + CONTEXT_CHARS)
        while 0 < left < start and not self.text[left - 1].isspace():
            left += 1
        while end < right < len(self.text) and not self.text[right].isspace():
            right -= 1
        lead, tail = "… " if left else "", " …" if right < len(self.text) else ""
        return f"{lead}{self.display(left, right)}{tail}"

    def run(self, position: int) -> tuple[int, int]:
        """The bounds of the text around ``position`` that no tag interrupts."""
        start = max(offset for offset in self.breaks if offset <= position)
        end = min((offset for offset in self.breaks if offset > position), default=len(self.text))
        return start, end


@dataclass
class _Element:
    tag: str
    anchor: str
    definition: str
    is_code: bool
    in_article: bool


class _PageParser(HTMLParser):
    """Collects the prose blocks of a page's article, each with its nearest anchor.

    The ``<dt>`` of a definition holds its id and viewcode link while the docstring sits in the
    ``<dd>`` beside it, so both are handed to the enclosing ``<dl>`` for that ``<dd>`` to inherit.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.has_article = False
        self._open = [_Element("", "", "", is_code=False, in_article=False)]
        self._block: Block | None = None

    def _flush(self) -> None:
        if self._block is not None and self._block.text.strip():
            self.blocks.append(self._block)
        self._block = None

    def _current_block(self) -> Block:
        if self._block is None:
            top = self._open[-1]
            self._block = Block(top.anchor, top.definition)
        return self._block

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parent = self._open[-1]
        attributes = {name: value or "" for name, value in attrs}
        is_article = tag == "article" and attributes.get("role") == "main"
        self.has_article |= is_article
        is_code = tag in _CODE_TAGS or "sig" in attributes.get("class", "").split()
        if parent.in_article and not parent.is_code:
            if tag == "code":
                block = self._current_block()
                block.breaks.append(len(block.text))
                block.text += CODE
                block.code.append("")
                block.breaks.append(len(block.text))
            elif tag not in _INLINE_TAGS:
                self._flush()
            elif self._block is not None:
                self._block.breaks.append(len(self._block.text))
        if tag in _VOID_TAGS:
            return
        self._open.append(
            _Element(
                tag=tag,
                anchor=attributes.get("id") or parent.anchor,
                definition=parent.definition,
                is_code=parent.is_code or is_code,
                in_article=parent.in_article or is_article,
            )
        )
        _, viewcode, definition = attributes.get("href", "").partition(VIEWCODE_DIR)
        signature = next((e for e in reversed(self._open) if e.tag == "dt"), None)
        if viewcode and signature is not None:
            signature.definition = definition

    def handle_endtag(self, tag: str) -> None:
        depth = next((i for i in range(len(self._open) - 1, 0, -1) if self._open[i].tag == tag), 0)
        if not depth:
            return
        closed, parent = self._open[depth], self._open[depth - 1]
        if tag not in _INLINE_TAGS and tag != "code":
            self._flush()
        elif self._block is not None and not parent.is_code:
            self._block.breaks.append(len(self._block.text))
        if tag == "dt":
            parent.anchor, parent.definition = closed.anchor, closed.definition
        del self._open[depth:]

    def handle_data(self, data: str) -> None:
        top = self._open[-1]
        if not top.in_article:
            return
        if not top.is_code:
            self._current_block().text += data
        elif self._block is not None and self._block.code:
            self._block.code[-1] += data

    def close(self) -> None:
        super().close()
        self._flush()


@dataclass(frozen=True)
class Finding:
    rule: Rule
    page: str
    anchor: str
    markup: str
    text: str
    source: str | None

    def __str__(self) -> str:
        where = f"{self.page}#{self.anchor}" if self.anchor else self.page
        lines = [f"{where}: {self.rule.name}: {self.markup}", f"  text:   {self.text}"]
        if self.source:
            lines.append(f"  source: {self.source}")
        return "\n".join([*lines, f"  fix:    {self.rule.fix}"])


def _definition_lines(source: str, qualname: str) -> tuple[int, int] | None:
    """First and last line of ``qualname``, or of its innermost enclosing class that is found."""
    node: ast.AST = ast.parse(source)
    span = None
    for name in qualname.split("."):
        for child in ast.iter_child_nodes(node):
            if (
                isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
                and child.name == name
                and not any(
                    ast.unparse(decorator) in {"overload", "typing.overload"}
                    for decorator in child.decorator_list
                )
            ):
                node, span = child, (child.lineno, child.end_lineno or child.lineno)
                break
        else:
            break
    return span


def _leak_line(source: str, span: tuple[int, int] | None, block: Block, start: int) -> int | None:
    lines = source.splitlines(keepends=True)
    first, last = span or (1, len(lines))
    scope = "".join(lines[first - 1 : last]).translate(_SMART_PUNCTUATION)
    run_start, run_end = block.run(start)
    run = block.text[run_start:run_end].translate(_SMART_PUNCTUATION)
    match = re.search(r"\s+".join(map(re.escape, run.split())), scope)
    if match is None:
        return None
    leaked_word = block.text[start:run_end].translate(_SMART_PUNCTUATION).split()[0]
    leak = scope.find(leaked_word, match.start())
    return first + scope.count("\n", 0, max(leak, match.start()))


def _first_file(root: Path, *candidates: str) -> str | None:
    return next((c for c in candidates if (root / c).is_file()), None)


def _anchor_module(root: Path, anchor: str) -> str | None:
    """The file of the longest module path in ``anchor``. Heading ids never contain a dot."""
    parts = anchor.removeprefix("module-").split(".")
    if len(parts) == 1 and not anchor.startswith("module-"):
        return None
    stems = ("/".join(parts[:length]) for length in range(len(parts), 0, -1))
    return _first_file(root, *(f"{s}{end}" for s in stems for end in (".py", "/__init__.py")))


def locate_source(root: Path, page: str, block: Block, start: int) -> str | None:
    """The file, and the line if known, of the leaked text at ``block.text[start]``.

    Sphinx gives module and data docstrings no viewcode link, so text without one can come from
    the page's own file or from the module its anchor names.
    """
    if block.definition:
        module, _, qualname = block.definition.partition("#")
        stem = module.removesuffix(".html")
        path = _first_file(root, f"{stem}.py", f"{stem}/__init__.py")
        if path is None:
            return None
        source = (root / path).read_text(encoding="utf-8")
        span = _definition_lines(source, qualname)
        line = _leak_line(source, span, block, start) or (span[0] if span else None)
        return f"{path}:{line}" if line else path

    page_stem = f"docs/{page.removesuffix('.html')}"
    page_file = _first_file(root, f"{page_stem}.md", f"{page_stem}.rst")
    paths = [path for path in (page_file, _anchor_module(root, block.anchor)) if path]
    for path in paths:
        line = _leak_line((root / path).read_text(encoding="utf-8"), None, block, start)
        if line:
            return f"{path}:{line}"
    return paths[-1] if paths else None


def documentation_pages(build_dir: Path) -> Iterator[tuple[str, list[Block]]]:
    for path in sorted(build_dir.rglob("*.html")):
        page = path.relative_to(build_dir).as_posix()
        if page.startswith(VIEWCODE_DIR):
            continue
        parser = _PageParser()
        parser.feed(path.read_text(encoding="utf-8"))
        parser.close()
        if parser.has_article:
            yield page, parser.blocks


def scan(build_dir: Path, root: Path = REPO_ROOT) -> tuple[int, list[Finding]]:
    pages = 0
    findings = []
    for page, blocks in documentation_pages(build_dir):
        pages += bool(blocks)
        findings += [
            Finding(
                rule=rule,
                page=page,
                anchor=block.anchor,
                markup=block.display(*match.span()),
                text=block.excerpt(*match.span()),
                source=locate_source(root, page, block, match.start()),
            )
            for block in blocks
            for rule in RULES
            for match in rule.pattern.finditer(block.text)
        ]
    if not pages:
        raise NoPagesError(
            f"no documentation pages in {build_dir}. Run `make -C docs html` first. If you did, "
            'the theme no longer wraps a page in <article role="main">.'
        )
    return pages, findings


def self_test() -> list[str]:
    problems = []
    for rule in RULES:
        with tempfile.TemporaryDirectory() as directory:
            build_dir = Path(directory)
            for name, body in (("clean", CLEAN_BODY), ("planted", rule.planted)):
                (build_dir / f"{name}.html").write_text(
                    f'<html><body><article role="main"><section id="{name}-section">{body}'
                    "</section></article></body></html>",
                    encoding="utf-8",
                )
            try:
                pages, findings = scan(build_dir, root=build_dir)
            except NoPagesError as exc:
                problems.append(f"{rule.name}: {exc}")
                continue
        if pages != 2:
            problems.append(f"{rule.name}: read {pages} of 2 pages")
        found = [(finding.page, finding.anchor, finding.rule.name) for finding in findings]
        if found != [("planted.html", "planted-section", rule.name)]:
            problems.append(f"{rule.name}: expected only the planted defect, found {found}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when docs markup is published as raw text.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument(
        "--self-test", action="store_true", help="check the rules themselves; needs no build"
    )
    args = parser.parse_args(argv)

    if args.self_test:
        problems = self_test()
        for problem in problems:
            print(f"error: self-test: {problem}", file=sys.stderr)
        if not problems:
            print(f"ok: all {len(RULES)} rules catch their planted defect and pass a clean page.")
        return 1 if problems else 0

    try:
        pages, findings = scan(args.build_dir)
    except NoPagesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if findings:
        print(f"error: {len(findings)} piece(s) of markup are published as text:", file=sys.stderr)
        for finding in findings:
            print(f"\n{finding}", file=sys.stderr)
        return 1
    print(f"ok: no raw markup in {pages} documentation pages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
