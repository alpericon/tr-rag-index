"""Chunkers (PLAN-M2 T3). Every chunker returns sorted, non-empty character Spans. Fixed windows follow token
boundaries, so with byte-level BPE a window can start with the space its first token carries; struct chunks
start and end on sentence boundaries.

Token counts use the caller's token offsets for the whole document (the Qwen3 reference tokenizer in practice).
"""
import bisect
import re

from trrag.data.types import Span

# Inline wiki heading: a run of "=", a space, at most 100 characters, a space, the same run, delimited by
# whitespace. The cap keeps long math fragments ("= ∑ ... =") from matching; a short "a = b = c" can still
# match, which only starts a new section there.
HEADING = re.compile(r"(?<!\S)(=+) [^=\n]{1,100}? \1(?!\S)")
# Sentence end: . ! or ? followed by whitespace and an uppercase letter, digit or opening quote/bracket.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"“'(])")


def fixed_windows(doc_id: str, offsets, n: int, overlap: int = 0) -> list[Span]:
    """Consecutive windows of n tokens; the next window starts n - overlap tokens later."""
    stride = n - overlap
    if stride <= 0:
        raise ValueError("overlap must be smaller than n")
    out = []
    i = 0
    while i < len(offsets):
        j = min(i + n, len(offsets))
        out.append(Span(doc_id, offsets[i][0], offsets[j - 1][1]))
        if j == len(offsets):
            break
        i += stride
    return out


def _strip(text: str, start: int, end: int) -> tuple[int, int]:
    piece = text[start:end]
    return start + len(piece) - len(piece.lstrip()), end - len(piece) + len(piece.rstrip())


def _units(text: str) -> list[list[tuple[int, int]]]:
    """Sections (split before every heading), each a list of sentence ranges; headings are never split."""
    headings = [m.span() for m in HEADING.finditer(text)]
    starts = sorted({0, *(a for a, _ in headings)})
    sections = []
    for a, b in zip(starts, starts[1:] + [len(text)]):
        cuts = [
            m.end()
            for m in SENTENCE_END.finditer(text, a, b)
            if not any(h0 < m.start() < h1 for h0, h1 in headings)
        ]
        sentences = []
        for s, e in zip([a, *cuts], [*cuts, b]):
            s, e = _strip(text, s, e)
            if s < e:
                sentences.append((s, e))
        if sentences:
            sections.append(sentences)
    return sections


def struct_chunks(doc_id: str, text: str, offsets, n: int) -> list[Span]:
    """Split at headings, then pack whole sentences up to n tokens; a sentence longer than n is windowed."""
    token_ends = [o[1] for o in offsets]
    token_starts = [o[0] for o in offsets]

    def tokens_in(s: int, e: int) -> list[tuple[int, int]]:
        """Tokens overlapping [s, e), clipped to it. Byte-level BPE tokens carry their leading space, so a
        token can start just before a sentence (e.g. " ==" for a heading)."""
        lo, hi = bisect.bisect_right(token_ends, s), bisect.bisect_left(token_starts, e)
        return [(max(a, s), min(b, e)) for a, b in offsets[lo:hi]]

    out: list[Span] = []
    for sentences in _units(text):
        cur_start = cur_end = None
        for s, e in sentences:
            if len(tokens_in(s, e)) > n:
                if cur_start is not None:
                    out.append(Span(doc_id, cur_start, cur_end))
                    cur_start = None
                out.extend(fixed_windows(doc_id, tokens_in(s, e), n))
            elif cur_start is not None and len(tokens_in(cur_start, e)) <= n:
                # Count the packed range itself: the tokenizer also emits tokens between sentences.
                cur_end = e
            else:
                if cur_start is not None:
                    out.append(Span(doc_id, cur_start, cur_end))
                cur_start, cur_end = s, e
        if cur_start is not None:
            out.append(Span(doc_id, cur_start, cur_end))
    return out
