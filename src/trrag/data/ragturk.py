"""Loader for the RAGTurk Wikipedia part (metunlp/ragturk, formal_5k/dataset/json/*.json).

Each file holds one article with its chunks (character offsets into the article text) and its questions
(gold = related chunk ids). Gold is turned into merged character spans so that any chunking can be scored.
"""
import json
from pathlib import Path

from trrag.data.types import Chunk, Document, Question, Span, merge_spans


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
    if piece.strip() and piece.strip() == content.strip():
        lead = len(piece) - len(piece.lstrip())
        trail = len(piece) - len(piece.rstrip())
        return start + lead, end - trail
    raise ValueError(f"chunk {chunk['id']}: content does not match text[{start}:{end}]")


def locate_answer(answer: str, gold, text: str) -> tuple[Span, ...]:
    """Every exact occurrence of the answer that lies inside one gold span (case-sensitive).

    The answer is stripped of whitespace and of trailing "." / "!" first: many factual answers are written
    as sentences ("Nysa ailesi.") and would otherwise never match (M0 review 2, finding 2).
    """
    a = answer.strip().rstrip(".!").strip()
    if not a:
        return ()
    found = []
    for g in gold:
        i = text.find(a, g.start, g.end)
        while i != -1:
            found.append(Span(g.doc_id, i, i + len(a)))
            i = text.find(a, i + 1, g.end)
    return tuple(found)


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
        gold = merge_spans(by_id[cid].span for cid in q["related_chunk_ids"])
        questions.append(
            Question(
                f"{doc.doc_id}#q{i}",
                doc.doc_id,
                q["question"],
                q["answer"],
                q["category"],
                gold,
                locate_answer(q["answer"], gold, doc.text),
            )
        )
    return doc, chunks, questions
