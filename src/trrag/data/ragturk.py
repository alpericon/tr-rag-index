"""Loader for the RAGTurk Wikipedia part (metunlp/ragturk, formal_5k/dataset/json/*.json).

Each file holds one article with its chunks (character offsets into the article text) and its questions
(gold = related chunk ids). Gold is turned into merged character spans so that any chunking can be scored.
"""
import json
import re
from pathlib import Path

from trrag.data.types import Chunk, Document, Question, Span, merge_spans

# Text between two gold chunks that carries no content: whitespace and wiki section headings ("== X ==").
# Every multi-chunk gold in the release is 2-3 consecutive chunks split only by such gaps (M0 report), so
# they form one evidence region (design §4, option A, approved 2026-11-25).
EMPTY_GAP = re.compile(r"\s*(={2,}[^=\n]+={2,}\s*)*")


def merge_across_empty_gaps(spans: tuple[Span, ...], text: str) -> tuple[Span, ...]:
    """Merge sorted, non-overlapping spans of one document when the text between them is EMPTY_GAP."""
    out: list[Span] = []
    for s in spans:
        if out and EMPTY_GAP.fullmatch(text[out[-1].end : s.start]):
            out[-1] = Span(s.doc_id, out[-1].start, s.end)
        else:
            out.append(s)
    return tuple(out)


def _normalize(text: str, chunk: dict) -> tuple[int, int]:
    """Return (start, end) such that text[start:end] is the chunk content.

    Stored offsets either match the content exactly, or include whitespace that the stored content was
    stripped of; in that case the span is narrowed to the stripped bounds. Anything else is an error.
    """
    start, end = int(chunk["start_char"]), int(chunk["end_char"])
    content = chunk["content"]
    piece = text[start:end]
    if piece == content:
        return start, end
    if piece.strip() == content.strip():
        lead = len(piece) - len(piece.lstrip())
        trail = len(piece) - len(piece.rstrip())
        return start + lead, end - trail
    raise ValueError(f"chunk {chunk['id']}: content does not match text[{start}:{end}]")


def load_article(path: str | Path) -> tuple[Document, list[Chunk], list[Question]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    art = raw["article"]
    doc = Document(art["id"], art["title"], art["content"])
    chunks = []
    for c in raw["chunks"]:
        s, e = _normalize(doc.text, c)
        chunks.append(Chunk(doc.doc_id, c["id"], s, e))
    by_id = {c.chunk_id: c for c in chunks}
    questions = []
    for i, q in enumerate(raw["questions"]["items"]):
        missing = [cid for cid in q["related_chunk_ids"] if cid not in by_id]
        if missing:
            raise ValueError(f"{doc.doc_id} question {i}: unknown chunk ids {missing}")
        gold = merge_across_empty_gaps(
            merge_spans(by_id[cid].span for cid in q["related_chunk_ids"]), doc.text
        )
        questions.append(
            Question(f"{doc.doc_id}#q{i}", doc.doc_id, q["question"], q["answer"], q["category"], gold)
        )
    return doc, chunks, questions
