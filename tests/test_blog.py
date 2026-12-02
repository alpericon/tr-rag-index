"""The Turkish blog post (docs/blog.md) may only quote numbers that the generated report states.

The blog uses Turkish number format (4.463 questions, 56,2%), the report English format (4,463, 56.2). Both are
normalised before comparing, so a typo or a number that drifted from results/ fails here.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOG = ROOT / "docs" / "blog.md"
REPORT = ROOT / "docs" / "report.md"

TR_NUM = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?")
EN_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def tr_numbers(text: str) -> set[str]:
    return {m.replace(".", "").replace(",", ".") for m in TR_NUM.findall(text)}


def en_numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in EN_NUM.findall(text)}


def test_number_formats():
    assert tr_numbers("4.463 soru, %56,2 ve +8,20 puan; 512 token") == {"4463", "56.2", "8.20", "512"}
    assert en_numbers("4,463 questions, 56.2% and +8.20; 512 tokens") == {"4463", "56.2", "8.20", "512"}


def test_blog_exists():
    assert BLOG.exists()


def test_every_blog_number_is_in_the_report():
    blog = BLOG.read_text(encoding="utf-8")
    body = LINK.sub("]()", blog)  # link targets (file names) are not claims
    missing = sorted(tr_numbers(body) - en_numbers(REPORT.read_text(encoding="utf-8")))
    assert not missing, f"numbers in docs/blog.md that docs/report.md does not state: {missing}"


def test_links_and_figures_resolve():
    blog = BLOG.read_text(encoding="utf-8")
    targets = [t.split("#")[0] for t in LINK.findall(blog) if not t.startswith(("http://", "https://", "#"))]
    assert any(t.startswith("figures/") for t in targets)
    broken = [t for t in targets if not (BLOG.parent / t).exists()]
    assert not broken, f"broken links in docs/blog.md: {broken}"
