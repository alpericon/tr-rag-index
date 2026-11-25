"""Budgeted coverage: how much of the gold text lands in a fixed-size context (design §4, PLAN-M0 T5).

Ranked spans are added in order until `budget` tokens are used. The span that crosses the budget is cut at
a token boundary, so every configuration uses the full budget and large chunks get no free text. Coverage
is measured on the union of retrieved characters: overlapping chunks spend tokens twice but cover once.
"""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from trrag.data.types import Span, merge_spans

TokenOffsets = Callable[[str], list[tuple[int, int]]]


@dataclass(frozen=True)
class CoverageResult:
    hit: bool  # PRIMARY (design §4, option A): >= threshold of all gold chars, the question's spans pooled
    hit_all: bool  # every gold region covered >= threshold
    hit_any: bool  # at least one gold region covered >= threshold
    span_recall: float  # covered gold chars / all gold chars
    tokens_used: int


def fill_context(
    ranked: Sequence[Span], budget: int, texts: Mapping[str, str], token_offsets: TokenOffsets
) -> tuple[list[Span], int]:
    """Return the spans that fit in `budget` tokens (the last one possibly cut) and the tokens used."""
    taken, used = [], 0
    for s in ranked:
        if used >= budget:
            break
        offs = token_offsets(texts[s.doc_id][s.start : s.end])
        if not offs:
            continue
        room = budget - used
        if len(offs) <= room:
            taken.append(s)
            used += len(offs)
        else:
            taken.append(Span(s.doc_id, s.start, s.start + offs[room - 1][1]))
            used = budget
    return taken, used


def _overlap(region: Span, covered: Sequence[Span]) -> int:
    return sum(
        max(0, min(region.end, c.end) - max(region.start, c.start))
        for c in covered
        if c.doc_id == region.doc_id
    )


def coverage_at_budget(
    ranked: Sequence[Span],
    gold: Sequence[Span],
    budget: int,
    texts: Mapping[str, str],
    token_offsets: TokenOffsets,
    threshold: float = 0.5,
) -> CoverageResult:
    if not gold:
        raise ValueError("a question needs at least one gold span")
    taken, used = fill_context(ranked, budget, texts, token_offsets)
    covered = merge_spans(taken)
    regions = merge_spans(gold)
    overlaps = [_overlap(g, covered) for g in regions]
    hits = [o / len(g) >= threshold for o, g in zip(overlaps, regions)]
    recall = sum(overlaps) / sum(len(g) for g in regions)
    return CoverageResult(
        hit=recall >= threshold,
        hit_all=all(hits),
        hit_any=any(hits),
        span_recall=recall,
        tokens_used=used,
    )


def answer_in_context(
    ranked: Sequence[Span],
    answer_spans: Sequence[Span],
    budget: int,
    texts: Mapping[str, str],
    token_offsets: TokenOffsets,
) -> bool:
    """RQ1 second metric: is at least one in-gold answer occurrence fully inside the budgeted context?

    Unlike `hit`, this does not ask for half of the (chunk-sized) gold region, so small chunks are not
    penalized for leaving out gold text that is not the answer (M0 review finding 1). Only questions whose
    answer occurs verbatim inside the gold are eligible.
    """
    if not answer_spans:
        raise ValueError("question is not eligible: no answer occurrence inside the gold")
    taken, _ = fill_context(ranked, budget, texts, token_offsets)
    covered = merge_spans(taken)
    return any(
        any(c.doc_id == a.doc_id and c.start <= a.start and a.end <= c.end for c in covered)
        for a in answer_spans
    )
