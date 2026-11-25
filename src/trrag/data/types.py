"""Core data types. All offsets are character offsets into Document.text, end-exclusive."""
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Span:
    doc_id: str
    start: int
    end: int

    def __len__(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    start: int
    end: int

    @property
    def span(self) -> Span:
        return Span(self.doc_id, self.start, self.end)


@dataclass(frozen=True)
class Question:
    qid: str
    doc_id: str
    text: str
    answer: str
    category: str
    gold: tuple[Span, ...]
    answer_spans: tuple[Span, ...] = ()  # exact occurrences of the stripped answer inside the gold


def merge_spans(spans) -> tuple[Span, ...]:
    """Sort spans and merge the ones that overlap or touch (same document only)."""
    merged: list[Span] = []
    for s in sorted(spans):
        last = merged[-1] if merged else None
        if last and last.doc_id == s.doc_id and s.start <= last.end:
            merged[-1] = Span(s.doc_id, last.start, max(last.end, s.end))
        else:
            merged.append(s)
    return tuple(merged)
