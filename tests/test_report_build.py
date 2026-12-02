"""M6 report build (PLAN-M6 T2): docs/report.md and the README summary block are generated and kept current."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_report  # noqa: E402

from trrag import report as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
README = "# x\n\nhand text\n\n<!-- gen:summary -->\nold\n<!-- /gen:summary -->\n\nmore hand text\n"


def test_splice_replaces_only_the_block():
    out = build_report.splice(README, "new\nlines")
    assert out == "# x\n\nhand text\n\n<!-- gen:summary -->\nnew\nlines\n<!-- /gen:summary -->\n\nmore hand text\n"
    assert build_report.splice(out, "new\nlines") == out


@pytest.mark.parametrize("text", ["no markers\n", README + README, "<!-- /gen:summary -->\n<!-- gen:summary -->\n"])
def test_splice_needs_exactly_one_block(text):
    with pytest.raises(ValueError, match="gen:summary"):
        build_report.splice(text, "x")


def test_placeholders():
    assert R.placeholders("a {{x}} {{ y }} {{x}}") == {"x", "y"}


@pytest.fixture(scope="module")
def res():
    return R.load(ROOT)


def test_check_finds_a_stale_report_and_accepts_a_fresh_one(tmp_path, res):
    (tmp_path / "docs").mkdir()
    for name in ("report.tmpl.md", "readme_summary.tmpl.md"):
        shutil.copy(ROOT / "docs" / name, tmp_path / "docs" / name)
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    (tmp_path / "docs" / "report.md").write_text("stale\n", encoding="utf-8")
    stale = build_report.check(tmp_path, res)
    assert {p.name for p in stale} == {"report.md", "README.md"}
    build_report.write(tmp_path, res)
    assert build_report.check(tmp_path, res) == {}
    assert "hand text" in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_committed_report_and_readme_are_current(res):
    """The M6 criterion: every number in the report and README equals the one regenerated from results/."""
    stale = build_report.check(ROOT, res)
    assert stale == {}, "run: python scripts/build_report.py\n" + "\n".join(stale.values())


def test_run_files_sort_the_same_on_every_platform(tmp_path):
    """Windows paths compare case-insensitively; the report order must not depend on that."""
    for name in ("struct-256__bge-m3", "struct-256__Qwen__x"):
        (tmp_path / f"{name}.summary.json").write_text("{}", encoding="utf-8")
    assert [p.name for p in R.summary_files(tmp_path)] == ["struct-256__Qwen__x.summary.json",
                                                         "struct-256__bge-m3.summary.json"]
