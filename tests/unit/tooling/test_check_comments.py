from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "check_comments.py"

_spec = importlib.util.spec_from_file_location("check_comments", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
sys.modules["check_comments"] = mod
_spec.loader.exec_module(mod)


def _scan(source: str) -> list[str]:
    return [str(f) for f in mod.scan_source(textwrap.dedent(source).encode(), "example.py")]


@pytest.mark.parametrize(
    "line",
    [
        "import os  # noqa",
        "import os  # noqa: F401",
        "import os  # NOQA:F401,E501",
        "x = f()  # type: ignore",
        "x = f()  # type: ignore[no-any-return]",
        "x = f()  # type: ignore[call-arg, arg-type]",
        "if x:  # pragma: no cover",
        "if x:  # pragma: no branch",
        "x = [1,2]  # fmt: skip",
        "import os  # isort: skip",
        "import os  # type: ignore[attr-defined]  # noqa: F401",
        "raise KeyError(k)  # sdk-lint: allow raise-builtin - callers catch KeyError",
        'h = "http://x"  # sdk-lint: allow url-scheme - test fixture',
        "def f():  # docs-lint: allow ServerLimits",
        "#type:ignore",
    ],
)
def test_directives_pass(line: str) -> None:
    assert _scan(line + "\n") == []


@pytest.mark.parametrize("directive", ["# fmt: off", "# fmt: on", "# isort: skip_file"])
def test_full_line_directives_pass(directive: str) -> None:
    assert _scan(f"{directive}\nx = 1\n") == []


def test_full_line_and_inline_comments_fail_with_their_position() -> None:
    assert _scan(
        """
        # leading
        x = 1  # trailing
        def f():
            # indented
            return x
        """
    ) == [
        "example.py:2:1: # leading",
        "example.py:3:8: # trailing",
        "example.py:5:5: # indented",
    ]


@pytest.mark.parametrize(
    "line",
    [
        "import os  # noqa: F401 — re-exported",
        "import os  # noqa F401",
        "x = f()  # type: ignore[arg-type]  # mixed on purpose",
        "x = f()  # type: ignore because reasons",
        "x = []  # type: list[int]",
        "# type: note to self",
        "x = 1  # type: this explains the tricky bit",
        "x = 1  # noqa: E501  # type: why we do this",
        "if x:  # pragma: no cover - only on 3.10",
        "x = 1  # fmt: maybe",
        "x = 1  #: attribute doc",
        "x = 1  # api-version-literal",
        'v = "2025-10"  # api-version-literal: ok - a retired format',
        "raise KeyError(k)  # raise-builtin: a retired format",
        "x = 1  # noqa-ish remark",
        "x = 1  #",
    ],
)
def test_directives_with_extra_text_or_unknown_forms_fail(line: str) -> None:
    assert len(_scan(line + "\n")) == 1


def test_hash_inside_strings_and_docstrings_never_counts() -> None:
    assert (
        _scan(
            '''
            """Module # docstring."""

            def f(x):
                """Uses # inside.

                # Not a comment either.
                """
                s = "# string"
                b = b'# bytes'
                t = f"{x} # f-string {x!r}"
                r = r"""raw
                # still a string
                """
                return s, b, t, r
            '''
        )
        == []
    )


def test_shebang_and_encoding_pass_only_at_the_top() -> None:
    assert _scan("#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\nx = 1\n") == []
    assert _scan("# vim: set fileencoding=utf-8 :\nx = 1\n") == []
    assert _scan("x = 1\ny = 2\n# coding: utf-8\n#!/bin/sh\n") == [
        "example.py:3:1: # coding: utf-8",
        "example.py:4:1: #!/bin/sh",
    ]


@pytest.mark.parametrize(
    "source",
    [
        "x = 1  # coding: utf-8 plus prose\n",
        "\nx = 1  # coding: utf-8 plus prose\n",
        "x = 1\n# coding: utf-8\n",
    ],
)
def test_encoding_text_python_does_not_read_as_a_cookie_fails(source: str) -> None:
    assert len(_scan(source)) == 1


@pytest.mark.parametrize(
    "first_line",
    ["\f# -*- coding: utf-8 -*-", "# Å# coding: utf-8"],
)
def test_encoding_cookie_line_ends_only_where_python_ends_lines(first_line: str) -> None:
    source = f"{first_line}\nx = 1  # prose\n".encode()
    assert [str(f) for f in mod.scan_source(source, "example.py")] == ["example.py:2:8: # prose"]


def test_encoding_cookie_after_a_utf8_bom_passes() -> None:
    assert mod.scan_source(b"\xef\xbb\xbf# -*- coding: utf-8 -*-\nx = 1\n", "bom.py") == []


def test_untokenizable_source_is_reported(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("x = (\n")
    problems = mod.run([("bad.py", bad)], ())
    assert len(problems) == 1
    assert problems[0].startswith("bad.py: cannot tokenize:")


def _tree(root: Path) -> list[tuple[str, Path]]:
    files = {
        "pkg/clean.py": "x = 1\n",
        "pkg/sub/noisy.py": "x = 1  # noisy\n",
        "pkg/sub/quiet.py": "x = 1\n",
        "pkg/top.py": "# top\n",
    }
    for rel, body in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body)
    return [(rel, root / rel) for rel in sorted(files)]


def test_pending_paths_are_skipped(tmp_path: Path) -> None:
    files = _tree(tmp_path)
    assert mod.run(files, ("pkg/sub/", "pkg/top.py")) == []
    assert mod.run(files, ("pkg/sub/",)) == ["pkg/top.py:1:1: # top"]


def test_pending_entry_without_comments_is_reported_as_stale(tmp_path: Path) -> None:
    files = _tree(tmp_path)
    problems = mod.run(files, ("pkg/sub/", "pkg/top.py", "pkg/clean.py", "pkg/gone/"))
    assert problems == [
        "pkg/clean.py: holds no comments; remove it from PENDING in scripts/check_comments.py",
        "pkg/gone/: holds no comments; remove it from PENDING in scripts/check_comments.py",
    ]


def test_main_checks_given_paths_and_sets_the_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _tree(tmp_path)
    assert mod.main([str(tmp_path / "pkg" / "clean.py")]) == 0
    assert mod.main([str(tmp_path / "pkg")]) == 1
    out = capsys.readouterr().out.splitlines()
    assert [line.split(":", 1)[1] for line in out] == ["1:8: # noisy", "1:1: # top"]


def test_repository_is_clean_outside_pending_paths() -> None:
    files = [(rel, REPO_ROOT / rel) for rel in mod.repository_files(REPO_ROOT)]
    assert mod.run(files, mod.PENDING) == []
