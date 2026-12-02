"""Phase 2 helpers: generator and judge prompts, judge parsing, automatic metrics, sampling, label sheet
(PLAN-M5 T4)."""
import pytest

from trrag.answer import (
    NOT_FOUND,
    answer_prompt,
    cohen_kappa,
    contains_answer,
    context_passages,
    judge_prompt,
    label_sheet,
    parse_judge,
    read_labels,
    stratified_sample,
    token_f1,
)
from trrag.data.types import Question, Span
from trrag.eval.coverage import fill_context


def char_tokens(text):
    return [(i, i + 1) for i in range(len(text))]


def test_passages_are_exactly_the_budgeted_spans():
    texts = {"a": "0123456789", "b": "abcdefghij"}
    ranked = [Span("b", 0, 4), Span("a", 2, 8), Span("a", 0, 2)]
    taken, _ = fill_context(ranked, 7, texts, char_tokens)
    assert context_passages(ranked, 7, texts, char_tokens) == [texts[s.doc_id][s.start:s.end] for s in taken]
    assert context_passages(ranked, 7, texts, char_tokens) == ["abcd", "234"]


def test_answer_prompt_has_question_passages_in_order_and_the_not_found_phrase():
    p = answer_prompt("Başkent neresi?", ["Ankara başkenttir.", "İstanbul büyüktür."])
    assert "Başkent neresi?" in p and NOT_FOUND in p
    assert p.index("Ankara başkenttir.") < p.index("İstanbul büyüktür.")


def test_judge_prompt_shows_question_reference_answer_only():
    p = judge_prompt("Soru?", "Referans.", "Model cevabı.")
    for x in ("Soru?", "Referans.", "Model cevabı.", "DOĞRU", "YANLIŞ"):
        assert x in p
    assert "P3" not in p and "hybrid" not in p


@pytest.mark.parametrize("text, expected", [
    ("DOĞRU", True), ("YANLIŞ", False), (" Doğru.", True), ("yanlış\n", False), ("**DOĞRU**", True),
    ("DOĞRU değil, YANLIŞ", None), ("Emin değilim", None), ("", None),
])
def test_parse_judge(text, expected):
    assert parse_judge(text) is expected


def test_contains_answer_is_turkish_case_insensitive_and_strips_the_answer():
    assert contains_answer("Kurucusu İsmail Bey'dir.", "ismail bey.")
    assert contains_answer("ISPARTA'da doğdu", "Isparta")
    assert not contains_answer(NOT_FOUND, "Ankara")


def test_token_f1():
    assert token_f1("Ankara Türkiye'nin başkenti", "Ankara") == pytest.approx(2 * (1 / 4) * 1 / (1 / 4 + 1))
    assert token_f1("x", "y") == 0.0
    assert token_f1("Ankara", "ankara") == 1.0


def q(i, cat):
    return Question(f"d{i}#0", f"d{i}", "soru", "cevap", cat, (Span(f"d{i}", 0, 1),))


def test_stratified_sample_is_balanced_seeded_and_sorted():
    qs = [q(i, "FACTUAL") for i in range(40)] + [q(i + 100, "INTERPRETATION") for i in range(40)]
    s = stratified_sample(qs, 20, seed=1)
    assert sum(x.category == "FACTUAL" for x in s) == 10 and len(s) == 20
    assert [x.qid for x in s] == sorted(x.qid for x in s)
    assert s == stratified_sample(qs, 20, seed=1) and s != stratified_sample(qs, 20, seed=2)


def test_label_sheet_hides_pipeline_and_judge_and_round_trips():
    answers = {p: {f"d{i}#0": f"cevap {i}-{j}" for i in range(10)} for j, p in enumerate(("B0", "P1", "P2", "P3"))}
    questions = {f"d{i}#0": (f"soru {i}", f"referans {i}") for i in range(10)}
    sheet, key = label_sheet(answers, questions, per_pipeline=2, seed=3)
    assert sheet.count("\n") == 1 + 8  # header + 8 rows
    assert not any(p in sheet for p in ("B0", "P1", "P2", "P3"))  # blind to the pipeline
    header = sheet.splitlines()[0]
    assert header == "id,soru,referans,cevap,etiket"
    assert sorted(v[0] for v in key.values()) == ["B0", "B0", "P1", "P1", "P2", "P2", "P3", "P3"]
    filled = "\n".join([header] + [line + "D" for line in sheet.splitlines()[1:]])
    labels = read_labels(filled)
    assert set(labels) == set(key) and all(v is True for v in labels.values())


def test_label_sheet_caps_per_pipeline_at_the_answers_available():
    answers = {p: {f"d{i}#0": "c" for i in range(3)} for p in ("B0", "P1")}
    questions = {f"d{i}#0": ("s", "r") for i in range(3)}
    sheet, key = label_sheet(answers, questions, per_pipeline=25, seed=3)  # a 20-question dev smoke, 25 per pipeline
    assert len(key) == 6 and sheet.count("\n") == 1 + 6


def test_read_labels_rejects_unknown_labels():
    with pytest.raises(ValueError):
        read_labels("id,soru,referans,cevap,etiket\nx1,a,b,c,belki")


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_phase2_records_and_summary():
    from trrag.answer import phase2_records, phase2_summary

    qinfo = {"d1#0": {"category": "FACTUAL", "reference": "Ankara", "eligible": True},
             "d2#0": {"category": "INTERPRETATION", "reference": "Uzun bir açıklama", "eligible": False}}
    answers = {"d1#0": "Ankara'dır.", "d2#0": NOT_FOUND}
    verdicts = {"d1#0": "DOĞRU", "d2#0": "belki"}
    recs = phase2_records(qinfo, answers, verdicts)
    by = {r["qid"]: r for r in recs}
    assert by["d1#0"]["judge"] == 1 and by["d1#0"]["contains"] == 1
    assert by["d2#0"]["judge"] == 0 and by["d2#0"]["unparsable"] is True  # pre-registered: unparsable = wrong
    assert by["d2#0"]["contains"] is None and by["d2#0"]["not_found"] is True
    s = phase2_summary(recs)
    assert s["ALL"]["judge"] == 50.0 and s["ALL"]["unparsable"] == 1 and s["ALL"]["not_found"] == 50.0
    assert s["FACTUAL"]["contains"] == 100.0 and s["INTERPRETATION"]["n"] == 1
