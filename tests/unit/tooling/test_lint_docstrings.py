from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "lint_docstrings.py"

_spec = importlib.util.spec_from_file_location("lint_docstrings", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
sys.modules["lint_docstrings"] = mod
_spec.loader.exec_module(mod)


needs_vale = pytest.mark.skipif(
    shutil.which("vale") is None or not (mod.REPO_ROOT / ".vale" / "styles" / "SDKDocs").is_dir(),
    reason="needs vale and the shared styles: run `vale sync`",
)


def _write(root: Path, rel: str, body: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body).lstrip("\n"), encoding="utf-8")
    return path


def _extract(root: Path, rel: str, body: str, exports: dict[str, set[str]] | None = None) -> Any:
    return mod.extract(_write(root, rel, body), exports or {}, root=root)


def test_public_docstrings_kept_private_ones_dropped(tmp_path: Path) -> None:
    extracted = _extract(
        tmp_path,
        "pinecone/things.py",
        '''
        """Module doc."""

        def public():
            """Public function."""

        def _private():
            """Private function."""

        class Thing:
            """Public class."""

            def __init__(self):
                """Constructor."""

            def method(self):
                """Public method."""

            def _helper(self):
                """Private method."""

        class _Hidden:
            def method(self):
                """Method of a private class."""
        ''',
    )
    assert extracted is not None
    text = extracted.text
    for kept in (
        "Module doc.",
        "Public function.",
        "Public class.",
        "Constructor.",
        "Public method.",
    ):
        assert kept in text
    for dropped in ("Private function.", "Private method.", "Method of a private class."):
        assert dropped not in text


def test_private_module_keeps_only_lazy_exports(tmp_path: Path) -> None:
    extracted = _extract(
        tmp_path,
        "pinecone/_client.py",
        '''
        """Private module doc."""

        class Pinecone:
            """Exported client."""

            def method(self):
                """Exported method."""

        def helper():
            """Internal helper."""
        ''',
        exports={"pinecone._client": {"Pinecone"}},
    )
    assert extracted is not None
    assert "Exported client." in extracted.text
    assert "Exported method." in extracted.text
    assert "Internal helper." not in extracted.text
    assert "Private module doc." not in extracted.text


def test_private_module_without_exports_yields_nothing(tmp_path: Path) -> None:
    assert _extract(tmp_path, "pinecone/_internal/x.py", 'def f():\n    """Doc."""\n') is None


def test_lines_map_back_to_source(tmp_path: Path) -> None:
    extracted = _extract(
        tmp_path,
        "pinecone/m.py",
        '''
        def first():
            """Summary.

            Second paragraph.
            """

        def second():
            """
            Starts on the next line.
            """
        ''',
    )
    assert extracted is not None
    out = extracted.text.splitlines()
    first, second = extracted.segments
    assert out[first.out_line - 1] == "Summary."
    assert out[first.out_line + 1] == "Second paragraph."
    assert first.src_line == 2
    # The docstring's leading newline is kept, so line 2 of the segment is
    # source line 9.
    assert out[second.out_line] == "Starts on the next line."
    assert second.src_line + 1 == 9


def test_allow_comment_names_rules(tmp_path: Path) -> None:
    extracted = _extract(
        tmp_path,
        "pinecone/m.py",
        '''
        # docs-lint: allow ServerLimits, SDKDocs.Backend
        @staticmethod
        def f():
            """Doc."""

        def g():  # docs-lint: allow StatusNumber
            """Doc."""

        def h():
            """Doc."""
        ''',
    )
    assert extracted is not None
    f, g, h = extracted.segments
    assert f.allowed == {"ServerLimits", "SDKDocs.Backend"}
    assert g.allowed == {"StatusNumber"}
    assert h.allowed == frozenset()


def test_map_alerts_reports_source_position_and_honors_allow(tmp_path: Path) -> None:
    src = _write(
        tmp_path,
        "pinecone/m.py",
        '''
        def f():
            """Summary.

            Takes about a second.
            """

        def g():  # docs-lint: allow ServerLimits
            """Takes about a second."""
        ''',
    )
    extracted = mod.extract(src, {}, root=tmp_path)
    assert extracted is not None
    out_path = tmp_path / "out.rst"
    f_seg, g_seg = extracted.segments
    vale_json = {
        str(out_path): [
            {
                "Line": f_seg.out_line + 2,
                "Span": [1, 20],
                "Check": "SDKDocs.ServerLimits",
                "Severity": "error",
                "Message": "m",
            },
            {
                "Line": g_seg.out_line,
                "Span": [1, 20],
                "Check": "SDKDocs.ServerLimits",
                "Severity": "error",
                "Message": "m",
            },
        ]
    }
    alerts = mod.map_alerts(vale_json, {str(out_path.resolve()): extracted})
    assert len(alerts) == 1
    (alert,) = alerts
    assert (alert.line, alert.col) == (4, 5)
    lines = src.read_text().splitlines()
    assert lines[alert.line - 1][alert.col - 1 :].startswith("Takes about")


def test_every_file_in_the_package_is_linted(tmp_path: Path) -> None:
    shim = _write(tmp_path, "pinecone/core/openapi/models.py", '"""A shim."""\n')
    assert mod.source_files(tmp_path / "pinecone") == [shim]


@needs_vale
def test_end_to_end_flags_a_server_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = _write(
        tmp_path,
        "pinecone/m.py",
        '''
        def f():
            """Upsert records.

            Each request holds 96 records per request and takes about a second.
            """
        ''',
    )
    extracted = mod.extract(src, {}, root=tmp_path)
    assert extracted is not None
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "m.rst"
    target.write_text(extracted.text, encoding="utf-8")
    alerts = mod.map_alerts(mod.run_vale(out_dir, "error"), {str(target.resolve()): extracted})
    found = {(a.line, a.check) for a in alerts}
    assert (4, "SDKDocs.ServerLimits") in found


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [
        (2, '{"Line":0,"Path":"","Text":"argument does not exist","Code":"E100","Span":0}'),
        (0, '{"Line":0,"Path":"","Text":"bad","Code":"E100","Span":0}'),
        (2, "{}"),
        (2, ""),
        (1, "not json"),
    ],
)
def test_vale_failure_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    returncode: int,
    stdout: str,
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode, stdout, "vale stderr")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        mod.run_vale(tmp_path, "warning")
    assert exc.value.code == 2
    assert "vale stderr" in capsys.readouterr().err


@needs_vale
def test_real_vale_runtime_error_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        mod.run_vale(tmp_path / "missing", "warning")
    assert exc.value.code == 2
    assert "E100" in capsys.readouterr().err


def test_section_lines_cover_google_style_fields() -> None:
    lines = [
        "Summary.",
        "",
        "Args:",
        "    name: The index name.",
        "        Continued description.",
        "",
        "Body paragraph after the section.",
        "Returns:",
        "    The index.",
    ]
    assert mod._section_lines(lines) == {2, 3, 4, 5, 7, 8}


def test_section_lines_leave_prose_sections_for_paragraph_checks() -> None:
    lines = [
        "Summary.",
        "",
        "Note:",
        "    One. Two. Three. Four sentences in a note.",
        "",
        "Warning:",
        "    A warning paragraph.",
    ]
    assert mod._section_lines(lines) == frozenset()


def test_shape_alert_falls_back_to_docstring_start(tmp_path: Path) -> None:
    src = _write(
        tmp_path,
        "pinecone/m.py",
        '''
        def f():
            """Summary.

            Body text here.
            """
        ''',
    )
    extracted = mod.extract(src, {}, root=tmp_path)
    assert extracted is not None
    files = mod.write_segments({str(src): extracted}, tmp_path / "out")
    sentence_file = next(p for p in files if "/sentence/" in p)
    base = {
        "Span": [1, 4],
        "Check": "SDKProse.SentenceLength",
        "Severity": "warning",
        "Message": "m",
    }
    found = mod.map_shape_alerts(
        {sentence_file: [{**base, "Line": 3, "Match": "Body text here."}]}, files
    )
    assert [(a.line, a.col) for a in found] == [(4, 5)]
    masked = mod.map_shape_alerts(
        {sentence_file: [{**base, "Line": 1, "Match": "****** gone."}]}, files
    )
    assert [a.line for a in masked] == [2]


@needs_vale
def test_end_to_end_paragraph_length_skips_field_sections(tmp_path: Path) -> None:
    src = _write(
        tmp_path,
        "pinecone/m.py",
        '''
        def f(name):
            """Create an index.

            One. Two. Three. Four sentences in the body.

            Args:
                name: One. Two. Three. Four sentences in a field.
            """
        ''',
    )
    extracted = mod.extract(src, {}, root=tmp_path)
    assert extracted is not None
    files = mod.write_segments({str(src): extracted}, tmp_path / "out")
    alerts = mod.map_shape_alerts(
        mod.run_vale(
            tmp_path / "out" / "paragraph", "warning", '.Name == "SDKProse.ParagraphLength"'
        ),
        files,
    )
    assert [(a.line, a.check) for a in alerts] == [(4, "SDKProse.ParagraphLength")]
