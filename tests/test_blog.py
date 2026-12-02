"""The Turkish blog post (docs/blog.md) may only quote numbers that the generated report states.

The blog uses Turkish number format (4.463 questions, 56,2%), the report English format (4,463, 56.2). Both are
normalised to signed values before comparing: every number in the blog must occur in the report with the same sign.
That alone cannot tell whether a number sits next to the right claim, so the headline numbers are also checked
against their own row of the report (KEY_CLAIMS). Digits inside identifiers (Qwen3, PLAN-M2, 4B) are ignored.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOG = ROOT / "docs" / "blog.md"
REPORT = ROOT / "docs" / "report.md"

_EDGE = r"(?<![\w.,+\-−])"
_TAIL = r"(?![\w\-]|[.,]\d)"
TR_NUM = re.compile(_EDGE + r"([+\-−]?)(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)" + _TAIL)
EN_NUM = re.compile(_EDGE + r"([+\-−]?)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)" + _TAIL)
LINK = re.compile(r"\]\(([^)\s]+)\)")
FIGURES = {"figures/primary_claims.png", "figures/phase2_accuracy.png"}

# (claim in the blog, the same claim's row in the report)
KEY_CLAIMS = [
    (r"temel çizgi[^\n]*%50,6", r"\| B0 \| [^|]+\| 50\.6 \|"),
    (r"C0, [^\n]*%56,2", r"\| P2 \| [^|]+\| 56\.2 \|"),
    (r"C1, [^\n]*%57,2", r"\| P3 \| [^|]+\| 57\.2 \|"),
    (r"hit@512'de 87,54, answer@512'de\s+97,65", r"C0 reaches 87\.54 hit@512 and 97\.65 answer@512"),
    (r"bge-reranker-v2-m3 ile yeniden sıralamak \+3,52", r"\| e5 → bge-reranker-v2-m3 \| e5 \| 4463 \| \d+ \| \d+ \| \+3\.52"),
    (r"lemmalı BM25'i \+8,20", r"\| ctx-bm25-lemma \| bm25-lemma \| 4463 \| \d+ \| \d+ \| \+8\.20"),
    (r"ms-marco-MiniLM-L12-v2`[^.]*Δ -15,06", r"\| e5 → ms-marco-MiniLM-L12-v2 \| e5 \| 4463 \| \d+ \| \d+ \| -15\.06"),
    (r"C1, C0'ı yalnızca \+0,43", r"\| hybrid\(ctx-bm25-lemma, ctx-e5\) → bge-reranker-v2-m3 \| hybrid\(bm25-lemma, e5\) → "
                                  r"bge-reranker-v2-m3 \| 4463 \| \d+ \| \d+ \| \+0\.43"),
    (r"lemmaları üzerinde çalıştırmak hit@512'yi \+4,37", r"\| bm25-lemma \| bm25-raw \| 4463 \| \d+ \| \d+ \| \+4\.37"),
    (r"Snowball kökleri\s+de işe yarıyor \(\+2,82\)", r"\| bm25-stem \| bm25-raw \| 4463 \| \d+ \| \d+ \| \+2\.82"),
    (r"bge-m3'ü \+1,23", r"\| e5 \| bge-m3 \| 4463 \| \d+ \| \d+ \| \+1\.23"),
    (r"hit@512'de Δ -45,15,", r"\| late-bge-m3 \| bge-m3 \| 4463 \| \d+ \| \d+ \| -45\.15"),
    (r"answer@512'de Δ -57,18", r"\| late-bge-m3 \| bge-m3 \| 1275 \| \d+ \| \d+ \| -57\.18"),
    (r"Uyum %87,0, Cohen kappası\s+0,729", r"hand labels on 87\.0% \(Cohen's kappa 0\.729\)"),
]
# A dot followed by one or two digits is an English decimal: in Turkish it would be 56,2, and TR_NUM skips it.
EN_DECIMAL = re.compile(r"(?<![\w.])\d+\.\d{1,2}(?![\d\w])")
CODE = re.compile(r"`[^`]*`")


def _values(pattern, text, thousands, decimal):
    out = set()
    for sign, num in pattern.findall(text):
        value = float(num.replace(thousands, "").replace(decimal, "."))
        out.add(("-" if sign in "-−" and sign else sign, value))
    return out


def tr_numbers(text: str) -> set[tuple[str, float]]:
    return _values(TR_NUM, text, ".", ",")


def en_numbers(text: str) -> set[tuple[str, float]]:
    return _values(EN_NUM, text, ",", ".")


def missing_numbers(blog: str, report: str) -> list[tuple[str, float]]:
    have = en_numbers(report)
    unsigned = {v for _, v in have}
    return sorted((s, v) for s, v in tr_numbers(blog) if ((s, v) not in have if s else v not in unsigned))


def test_number_formats():
    assert tr_numbers("4.463 soru, %56,2, +8,20 ve -19,84; 512 token, 1.024") == {
        ("", 4463), ("", 56.2), ("+", 8.2), ("-", 19.84), ("", 512), ("", 1024)}
    assert en_numbers("4,463 questions, 56.2%, +8.20 and -19.84; 512 tokens, 1,024") == {
        ("", 4463), ("", 56.2), ("+", 8.2), ("-", 19.84), ("", 512), ("", 1024)}


def test_identifiers_are_not_numbers():
    assert tr_numbers("Qwen3-4B, PLAN-M2, fixed-512, e5, 2026-12-02") == set()


def test_sign_must_match():
    assert missing_numbers("Δ +19,84", "Δ -19.84") == [("+", 19.84)]
    assert missing_numbers("Δ -19,84 ve 19,84 puan", "Δ -19.84") == []
    assert missing_numbers("%87", "87.0%") == []


def test_english_decimals_are_flagged():
    assert EN_DECIMAL.findall("%99.9, Δ -99.99 ve 1.5 puan") == ["99.9", "99.99", "1.5"]
    assert EN_DECIMAL.findall("4.463 soru, 1.024 token, %56,2, Qwen3-4B") == []


def test_no_english_decimals_in_blog():
    body = CODE.sub("", LINK.sub("]()", BLOG.read_text(encoding="utf-8")))
    assert not EN_DECIMAL.findall(body), "use a decimal comma in docs/blog.md"


def test_blog_exists():
    assert BLOG.exists()


def test_every_blog_number_is_in_the_report():
    body = LINK.sub("]()", BLOG.read_text(encoding="utf-8"))  # link targets (file names) are not claims
    missing = missing_numbers(body, REPORT.read_text(encoding="utf-8"))
    assert not missing, f"numbers in docs/blog.md that docs/report.md does not state: {missing}"


def test_key_claims_match_their_report_rows():
    blog, report = BLOG.read_text(encoding="utf-8"), REPORT.read_text(encoding="utf-8")
    wrong = [(b, r) for b, r in KEY_CLAIMS if not (re.search(b, blog) and re.search(r, report))]
    assert not wrong, f"headline claims that do not match: {wrong}"


def test_links_and_figures_resolve():
    targets = [t.split("#")[0] for t in LINK.findall(BLOG.read_text(encoding="utf-8"))
               if not t.startswith(("http://", "https://", "#"))]
    assert FIGURES <= set(targets)
    broken = [t for t in targets if not (BLOG.parent / t).exists()]
    assert not broken, f"broken links in docs/blog.md: {broken}"
