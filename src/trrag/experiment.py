"""Helpers for the M2 runs (PLAN-M2 T6–T8): chunking registry, random baselines, selection rule, paired test."""
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence

from trrag.chunking import fixed_windows, struct_chunks
from trrag.data.types import Chunk, Question, Span
from trrag.eval.stats import mcnemar_exact

# name -> (kind, n tokens, overlap tokens)
CHUNKINGS = {
    "ragturk": ("ragturk", None, 0),
    "fixed-128": ("fixed", 128, 0),
    "fixed-256": ("fixed", 256, 0),
    "fixed-512": ("fixed", 512, 0),
    "fixed-1024": ("fixed", 1024, 0),
    "fixed-256-o64": ("fixed", 256, 64),
    "struct-256": ("struct", 256, 0),
    "struct-512": ("struct", 512, 0),
}


def build_chunking(name: str, doc_id: str, text: str, offsets, ragturk_chunks: Sequence[Chunk]) -> list[Span]:
    kind, n, overlap = CHUNKINGS[name]
    if kind == "ragturk":
        return [c.span for c in ragturk_chunks]
    if kind == "fixed":
        return fixed_windows(doc_id, offsets, n, overlap)
    return struct_chunks(doc_id, text, offsets, n)


def random_within_doc(spans: Sequence[Span], questions: Sequence[Question], seed: int) -> dict[str, list[int]]:
    """Baseline: the gold document's chunks in random order (how far finding the document alone gets)."""
    by_doc = defaultdict(list)
    for i, s in enumerate(spans):
        by_doc[s.doc_id].append(i)
    out = {}
    for q in questions:
        ids = list(by_doc[q.doc_id])
        random.Random(f"{seed}:{q.qid}").shuffle(ids)  # per-question seed: independent of question order
        out[q.qid] = ids
    return out


def random_corpus(spans: Sequence[Span], questions: Sequence[Question], seed: int, k: int) -> dict[str, list[int]]:
    return {q.qid: random.Random(f"{seed}:{q.qid}").sample(range(len(spans)), k) for q in questions}


def pick_rq1(summaries: Mapping[tuple[str, str], dict], retrievers: Sequence[str]) -> str:
    """PLAN-M2 rule: highest mean answer_in_context at the primary budget (512; ALL, eligible questions) over
    the retrievers; ties by mean hit at the same budget."""
    chunkings = sorted({c for c, _ in summaries})

    def key(c):
        rows = [summaries[(c, r)]["ALL"] for r in retrievers]
        return (statistics.fmean(x["answer_in_context"] for x in rows), statistics.fmean(x["hit"] for x in rows))

    return max(chunkings, key=key)


def paired_compare(a: Sequence[dict], b: Sequence[dict], metric: str) -> dict:
    """Exact McNemar on the questions where both records have a value for `metric` (wins = a right, b wrong)."""
    ra, rb = {r["qid"]: r for r in a}, {r["qid"]: r for r in b}
    if ra.keys() != rb.keys():
        raise ValueError("records must cover the same questions")
    pairs = [(ra[q][metric], rb[q][metric]) for q in ra if ra[q][metric] is not None and rb[q][metric] is not None]
    wins = sum(1 for x, y in pairs if x and not y)
    losses = sum(1 for x, y in pairs if y and not x)
    return {"n": len(pairs), "wins": wins, "losses": losses, "p": mcnemar_exact(wins, losses)}


def lexical_overlap(question: str, gold_text: str) -> float:
    """Jaccard overlap of Turkish-lowercased word sets (design §4 validity threat: BM25 vs LLM-written questions)."""
    from trrag.text import words

    q, g = set(words(question)), set(words(gold_text))
    return len(q & g) / len(q | g) if q | g else 0.0


def pick_best(summaries: Mapping[str, dict], candidates: Sequence[str], metric: str) -> str:
    """Highest ALL-questions `metric`; ties go to the candidate listed first (the simpler / reference one)."""
    return max(candidates, key=lambda c: (summaries[c]["ALL"][metric], -candidates.index(c)))


def parse_hybrid(name: str) -> list[str] | None:
    """'hybrid:a+b' -> ['a', 'b'] (RRF of the two rankings); anything else -> None."""
    return name.removeprefix("hybrid:").split("+") if name.startswith("hybrid:") else None
