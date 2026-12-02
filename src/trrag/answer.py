"""Phase 2, end to end (PLAN-M5 T4): what the generator sees, what the judge is asked, and the automatic metrics.

CPU-only and model-free: generation and judging run in the vLLM environment (scripts/gen_answers.py,
scripts/judge_answers.py) on prompts built here. The generator sees exactly the budgeted context the retrieval
metrics measure (`fill_context`, in rank order).
"""
import csv
import io
import random
from collections import Counter
from collections.abc import Mapping, Sequence

from trrag.eval.coverage import TokenOffsets, fill_context
from trrag.text import tr_lower, words

NOT_FOUND = "Bağlamda bulunamadı"
CATEGORIES = ("FACTUAL", "INTERPRETATION")

ANSWER_TEMPLATE = (
    "Aşağıdaki bağlamı kullanarak soruyu cevapla. Yalnızca bağlamdaki bilgiyi kullan. Cevap bağlamda yoksa "
    f"yalnızca \"{NOT_FOUND}\" yaz. Kısa ve doğrudan cevap ver.\n\n"
    "<bağlam>\n{passages}\n</bağlam>\n\n"
    "Soru: {question}\nCevap:"
)
JUDGE_TEMPLATE = (
    "Bir soru-cevap sisteminin cevabını referans cevaba göre değerlendiriyorsun.\n\n"
    "Soru: {question}\n"
    "Referans cevap: {reference}\n"
    "Sistemin cevabı: {answer}\n\n"
    "Sistemin cevabı referansla çelişmiyor ve sorunun istediği bilgiyi veriyorsa DOĞRU yaz. Cevap yanlış, "
    f"eksik, kısmen doğru ya da \"{NOT_FOUND}\" ise YANLIŞ yaz. Yalnızca tek kelime yaz: DOĞRU ya da YANLIŞ."
)


def context_passages(ranked, budget: int, texts: Mapping[str, str], token_offsets: TokenOffsets) -> list[str]:
    taken, _ = fill_context(ranked, budget, texts, token_offsets)
    return [texts[s.doc_id][s.start : s.end] for s in taken]


def answer_prompt(question: str, passages: Sequence[str]) -> str:
    body = "\n\n".join(f"[{i}] {p.strip()}" for i, p in enumerate(passages, 1))
    return ANSWER_TEMPLATE.format(passages=body, question=question)


def judge_prompt(question: str, reference: str, answer: str) -> str:
    return JUDGE_TEMPLATE.format(question=question, reference=reference.strip(), answer=answer.strip())


def parse_judge(text: str) -> bool | None:
    """DOĞRU -> True, YANLIŞ -> False; both, neither or empty -> None (counted as unparsable)."""
    t = tr_lower(text)
    yes, no = "doğru" in t, "yanlış" in t
    return None if yes == no else yes


def _strip_answer(answer: str) -> str:
    return answer.strip().rstrip(".!").strip()  # the eligibility normalization of design §4


def contains_answer(output: str, answer: str) -> bool:
    a = tr_lower(_strip_answer(answer))
    return bool(a) and a in tr_lower(output)


def token_f1(output: str, reference: str) -> float:
    o, r = Counter(words(output)), Counter(words(reference))
    common = sum((o & r).values())
    if not common:
        return 0.0
    p, rec = common / sum(o.values()), common / sum(r.values())
    return 2 * p * rec / (p + rec)


def stratified_sample(questions, n: int, seed) -> list:
    """n questions, half per category, seeded; returned in qid order."""
    out = []
    for cat in CATEGORIES:
        pool = sorted((q for q in questions if q.category == cat), key=lambda q: q.qid)
        out += random.Random(f"{seed}:{cat}").sample(pool, n // len(CATEGORIES))
    return sorted(out, key=lambda q: q.qid)


def label_sheet(answers: Mapping[str, Mapping[str, str]], questions: Mapping[str, tuple[str, str]],
                per_pipeline: int, seed) -> tuple[str, dict[str, tuple[str, str]]]:
    """A CSV for hand labelling, blind to pipeline and judge (rows shuffled, opaque ids), and the key
    {id: (pipeline, qid)} kept apart from it."""
    rng = random.Random(f"{seed}:labels")
    items = [(p, qid) for p in sorted(answers)
             for qid in rng.sample(sorted(answers[p]), min(per_pipeline, len(answers[p])))]
    rng.shuffle(items)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "soru", "referans", "cevap", "etiket"])
    key = {}
    for k, (p, qid) in enumerate(items, 1):
        rid = f"x{k:03d}"
        key[rid] = (p, qid)
        question, reference = questions[qid]
        w.writerow([rid, question, reference, answers[p][qid].strip(), ""])
    return buf.getvalue(), key


def read_labels(text: str) -> dict[str, bool]:
    """'D'/'doğru' -> True, 'Y'/'yanlış' -> False; any other value (also empty) is an error."""
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        v = tr_lower(row["etiket"].strip())
        if v in ("d", "doğru"):
            out[row["id"]] = True
        elif v in ("y", "yanlış"):
            out[row["id"]] = False
        else:
            raise ValueError(f"row {row['id']}: label must be D or Y, got {row['etiket']!r}")
    return out


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def phase2_records(qinfo: Mapping[str, dict], answers: Mapping[str, str], verdicts: Mapping[str, str]) -> list[dict]:
    """One record per question of one pipeline. An unparsable judge verdict counts as wrong and is flagged
    (PLAN-M5 T4, fixed before the test run). `contains` is None for questions not eligible (design §4)."""
    out = []
    for qid in sorted(qinfo):
        info, ans = qinfo[qid], answers[qid]
        v = parse_judge(verdicts[qid])
        out.append({
            "qid": qid, "category": info["category"], "judge": int(bool(v)), "unparsable": v is None,
            "contains": int(contains_answer(ans, info["reference"])) if info["eligible"] else None,
            "f1": token_f1(ans, info["reference"]), "not_found": NOT_FOUND.lower() in tr_lower(ans),
        })
    return out


def phase2_summary(records: Sequence[dict]) -> dict:
    def block(rs):
        el = [r["contains"] for r in rs if r["contains"] is not None]
        return {"n": len(rs), "judge": round(100 * sum(r["judge"] for r in rs) / len(rs), 2),
                "unparsable": sum(r["unparsable"] for r in rs),
                "contains": round(100 * sum(el) / len(el), 2) if el else None, "n_eligible": len(el),
                "f1": round(100 * sum(r["f1"] for r in rs) / len(rs), 2),
                "not_found": round(100 * sum(r["not_found"] for r in rs) / len(rs), 2)}
    out = {"ALL": block(records)}
    for cat in CATEGORIES:
        rs = [r for r in records if r["category"] == cat]
        if rs:
            out[cat] = block(rs)
    return out
