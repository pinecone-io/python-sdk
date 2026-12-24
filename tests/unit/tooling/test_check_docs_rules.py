"""Tests for scripts/check_docs_rules.py, which finds markup published as raw text."""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "check_docs_rules.py"

_spec = importlib.util.spec_from_file_location("check_docs_rules", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
sys.modules["check_docs_rules"] = mod
_spec.loader.exec_module(mod)

DOCSTRING_PAGE = """
<dl class="py class"><dt class="sig sig-object py" id="pinecone.thing.Thing">class Thing
<a class="reference internal" href="../_modules/pinecone/thing.html#Thing">[source]</a></dt>
<dd><p>Clean summary.</p>
<dl class="py method"><dt class="sig sig-object py" id="pinecone.thing.Thing.get">get()
<a class="reference internal" href="../_modules/pinecone/thing.html#Thing.get">[source]</a></dt>
<dd><p><strong>Don\N{RIGHT SINGLE QUOTATION MARK}t
pass ``x``.</strong></p></dd></dl>
<p>Later, <strong>read ``y``</strong>.</p></dd></dl>
"""

DOCSTRING_SOURCE = '''\
def get():
    """**Don't
    pass ``x``.**"""


class Thing:
    """Clean summary.

    Later, **read ``y``**.
    """

    def get(self):
        """**Don't
        pass ``x``.**
        """
'''


def _write_page(build_dir: Path, page: str, body: str) -> None:
    path = build_dir / page
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'<body><article role="main">{body}</article></body>', encoding="utf-8")


def _markup(tmp_path: Path, body: str) -> list[tuple[str, str]]:
    _write_page(tmp_path, "page.html", body)
    _, findings = mod.scan(tmp_path, root=tmp_path)
    return [(finding.rule.name, finding.markup) for finding in findings]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("<p>See :meth:<code>create()</code>.</p>", ("raw-role", ":meth:`create()`")),
        ("<p>See :py:class:`Index`.</p>", ("raw-role", ":py:class:`Index`")),
        ("<p>See {meth}`create`.</p>", ("raw-role", "{meth}`create`")),
        ("<p>.. code-block:: python</p>", ("raw-directive", ".. code-block::")),
        ("<p>:::{note} Text :::</p>", ("raw-directive", ":::{note}")),
        ("<li>An unclosed ``literal</li>", ("raw-backticks", "``")),
        ("<h2>The ``id`` field</h2>", ("raw-backticks", "``id``")),
        ("<p>**Pass <code>x</code>**, always.</p>", ("raw-bold", "**Pass `x`**")),
    ],
)
def test_leaked_markup_is_reported(tmp_path: Path, body: str, expected: tuple[str, str]) -> None:
    assert _markup(tmp_path, body) == [expected]


@pytest.mark.parametrize(
    "body",
    [
        "<p>Above 2**53 and up to 2**63 - 1.</p>",
        "<p>Pass **kwargs and **options through.</p>",
        "<p><code>``x`` :meth:`y` **z**</code></p>",
        '<div class="highlight"><pre><span>.. note:: ``x``</span></pre></div>',
        "<dl><dt class=\"sig\">f(<em>**a</em>, <em>b='``'</em>)</dt></dl>",
        "<p>At 10:30:<code>x</code>, the ratio is 16:9.</p>",
    ],
)
def test_ordinary_text_and_code_pass(tmp_path: Path, body: str) -> None:
    assert _markup(tmp_path, f"<p>Text.</p>{body}") == []


def test_text_outside_the_article_and_viewcode_listings_are_not_read(tmp_path: Path) -> None:
    _write_page(tmp_path, "page.html", "<p>Text.</p>")
    _write_page(tmp_path, "_modules/pinecone/thing.html", "<p>``leak``</p>")
    (tmp_path / "stub.html").write_text("<body><p>``leak``</p></body>", encoding="utf-8")
    assert mod.scan(tmp_path, root=tmp_path) == (1, [])


def test_docstring_leaks_name_their_own_anchor_and_source_line(tmp_path: Path) -> None:
    (tmp_path / "pinecone").mkdir()
    (tmp_path / "pinecone" / "thing.py").write_text(DOCSTRING_SOURCE, encoding="utf-8")
    build_dir = tmp_path / "html"
    _write_page(build_dir, "reference/models.html", DOCSTRING_PAGE)

    _, findings = mod.scan(build_dir, root=tmp_path)

    assert [(f.anchor, f.markup, f.source) for f in findings] == [
        ("pinecone.thing.Thing.get", "``x``", "pinecone/thing.py:14"),
        ("pinecone.thing.Thing", "``y``", "pinecone/thing.py:9"),
    ]


def test_a_docstring_leak_not_found_verbatim_names_the_definition(tmp_path: Path) -> None:
    (tmp_path / "pinecone").mkdir()
    (tmp_path / "pinecone" / "thing.py").write_text(
        "x = 1\n\n\nclass Thing:\n    def get(self): ...\n", encoding="utf-8"
    )
    build_dir = tmp_path / "html"
    _write_page(build_dir, "reference/models.html", DOCSTRING_PAGE)

    _, findings = mod.scan(build_dir, root=tmp_path)

    assert [f.source for f in findings] == ["pinecone/thing.py:5", "pinecone/thing.py:4"]


@pytest.mark.parametrize("decorator", ["overload", "typing.overload"])
def test_an_overloaded_method_leak_names_the_implementation_line(
    tmp_path: Path, decorator: str
) -> None:
    stub = f"    @{decorator}\n    def get(self): ...\n"
    (tmp_path / "pinecone").mkdir()
    (tmp_path / "pinecone" / "thing.py").write_text(
        f"class Thing:\n{stub}{stub}"
        '    def get(self):\n        """**Don\'t\n        pass ``x``.**"""\n',
        encoding="utf-8",
    )
    build_dir = tmp_path / "html"
    _write_page(build_dir, "reference/models.html", DOCSTRING_PAGE)

    _, findings = mod.scan(build_dir, root=tmp_path)

    assert findings[0].source == "pinecone/thing.py:8"


def test_literal_typographic_punctuation_keeps_the_line(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text(
        "# Guide\n\nReads retry \N{EM DASH} always,\n"
        "see **it\N{RIGHT SINGLE QUOTATION MARK}s safe** now.\n",
        encoding="utf-8",
    )
    build_dir = tmp_path / "html"
    _write_page(
        build_dir,
        "guide.html",
        "<p>Reads retry \N{EM DASH} always,\n"
        "see **it\N{RIGHT SINGLE QUOTATION MARK}s safe** now.</p>",
    )

    _, (finding,) = mod.scan(build_dir, root=tmp_path)

    assert finding.source == "docs/guide.md:4"


def test_prose_page_leaks_name_the_markdown_line(tmp_path: Path) -> None:
    (tmp_path / "docs" / "guides").mkdir(parents=True)
    (tmp_path / "docs" / "guides" / "retries.md").write_text(
        "# Retries\n\nText.\n\nSee :meth:`create`.\n", encoding="utf-8"
    )
    build_dir = tmp_path / "html"
    _write_page(
        build_dir,
        "guides/retries.html",
        '<section id="retries"><h1>Retries</h1><p>See :meth:<code>create</code>.</p></section>',
    )

    _, (finding,) = mod.scan(build_dir, root=tmp_path)

    assert (finding.anchor, finding.source) == ("retries", "docs/guides/retries.md:5")


MODULE_DOCSTRING_LEAK = (
    '<section id="module-pinecone.thing"><h2>Things</h2>'
    "<p><strong>Read ``x``.</strong></p></section>"
)
DATA_DOCSTRING_LEAK = (
    '<section id="things"><h2>Things</h2><dl class="py data">'
    '<dt class="sig sig-object py" id="pinecone.thing.AnyThing">AnyThing</dt>'
    "<dd><p><strong>Read ``y``.</strong></p></dd></dl></section>"
)


@pytest.mark.parametrize("module_file", ["pinecone/thing.py", "pinecone/thing/__init__.py"])
@pytest.mark.parametrize(
    ("body", "python", "page", "expected"),
    [
        (MODULE_DOCSTRING_LEAK, '"""Things.\n\n**Read ``x``.**\n"""\n', "", "{module}:3"),
        (DATA_DOCSTRING_LEAK, 'AnyThing = int\n"""**Read ``y``.**"""\n', "", "{module}:2"),
        (MODULE_DOCSTRING_LEAK, "", "Things\n\n**Read ``x``.**\n", "docs/reference/models.rst:3"),
        (DATA_DOCSTRING_LEAK, "AnyThing = int\n", "", "{module}"),
    ],
    ids=["automodule", "autodata", "page-text-under-a-module", "not-found"],
)
def test_leaks_without_a_viewcode_link_name_the_file_that_holds_them(
    tmp_path: Path, module_file: str, body: str, python: str, page: str, expected: str
) -> None:
    for name, content in (
        ("pinecone/__init__.py", ""),
        (module_file, python),
        ("docs/reference/models.rst", page),
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content, encoding="utf-8")
    build_dir = tmp_path / "html"
    _write_page(build_dir, "reference/models.html", body)

    _, (finding,) = mod.scan(build_dir, root=tmp_path)

    assert finding.source == expected.format(module=module_file)


def test_an_unlocated_leak_names_its_file_without_a_line(tmp_path: Path) -> None:
    (tmp_path / "pinecone").mkdir()
    (tmp_path / "pinecone" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pinecone" / "thing.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# Pinecone\n", encoding="utf-8")
    build_dir = tmp_path / "html"
    _write_page(build_dir, "guide.html", '<section id="pinecone"><p>``leak``</p></section>')
    _write_page(build_dir, "reference/models.html", DOCSTRING_PAGE)

    _, findings = mod.scan(build_dir, root=tmp_path)

    assert [f.source for f in findings] == [
        "docs/guide.md",
        "pinecone/thing.py",
        "pinecone/thing.py",
    ]


def test_report_gives_the_page_anchor_text_and_fix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = '<section id="ids"><p><strong>Read ``doc.id``.</strong> Always.</p></section>'
    _write_page(tmp_path, "page.html", body)
    assert mod.main(["--build-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "page.html#ids: raw-backticks: ``doc.id``" in err
    assert "text:   Read ``doc.id``. Always." in err
    assert "fix:    Move the code out of the bold" in err


@pytest.mark.parametrize("body", [None, "", "<pre>only code</pre>"])
def test_a_build_with_nothing_to_read_fails(
    tmp_path: Path, body: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    if body is not None:
        _write_page(tmp_path, "page.html", body)
    assert mod.main(["--build-dir", str(tmp_path)]) == 2
    assert "no documentation pages" in capsys.readouterr().err


def test_self_test_passes() -> None:
    assert mod.main(["--self-test"]) == 0


def test_self_test_fails_when_the_scan_reads_no_pages(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mod, "documentation_pages", lambda build_dir: iter(()))
    assert mod.main(["--self-test"]) == 1
    assert "no documentation pages" in capsys.readouterr().err


@pytest.mark.parametrize("pattern", ["(?!)", r"\w+"], ids=["misses-its-defect", "flags-clean-text"])
@pytest.mark.parametrize("broken", mod.RULES, ids=lambda rule: rule.name)
def test_self_test_fails_when_any_rule_breaks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    broken: Any,
    pattern: str,
) -> None:
    rules = [
        dataclasses.replace(rule, pattern=re.compile(pattern)) if rule is broken else rule
        for rule in mod.RULES
    ]
    monkeypatch.setattr(mod, "RULES", tuple(rules))
    assert mod.main(["--self-test"]) == 1
    assert "expected only the planted defect" in capsys.readouterr().err
