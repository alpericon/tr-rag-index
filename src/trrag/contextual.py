"""Contextual retrieval: an LLM writes a short context for each chunk; the index sees context + chunk (PLAN-M4 T1).

Generation itself runs in a separate vLLM environment (scripts/gen_contexts.py); this module only builds the
prompts and assembles the contextual texts, so it stays importable on CPU.
"""
import hashlib
import json
import unicodedata
from collections.abc import Mapping, Sequence

from trrag.data.types import Span

# Turkish adaptation of Anthropic's contextual retrieval prompt (PLAN-M4 "RQ4a"). The document comes first so
# that every chunk of a document shares the same prompt prefix (vLLM prefix caching).
PROMPT_TEMPLATE = (
    "<belge>\n{doc}\n</belge>\n"
    "Bu belgenin içinden konumlandırmak istediğimiz parça şu:\n"
    "<parça>\n{chunk}\n</parça>\n"
    "Bu parçayı belgenin geneli içinde konumlandıran, parçanın aranarak bulunmasını kolaylaştıracak kısa ve öz "
    "bir bağlam yaz. Yalnızca bağlamı yaz, başka bir şey yazma."
)
WINDOW_TOKENS = 7680  # documents longer than this (in Qwen3 tokens) are shown as a window around the chunk
FULL_MAX_HOURS, SUB_MAX_HOURS = 4.0, 12.0  # PLAN-M4 "Maliyet kapısı"


def decide_corpus(hours_full: float, hours_sub: float) -> str:
    """Cost-gate rule: the whole D1 corpus if it fits 4 h, else the 1000-doc sub-corpus if it fits 12 h, else stop."""
    if hours_full <= FULL_MAX_HOURS:
        return "full"
    return "sub" if hours_sub <= SUB_MAX_HOURS else "stop"


def prompt_template_hash() -> str:
    return hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


def doc_window(text: str, offsets: Sequence[tuple[int, int]], span: Span, max_tokens: int) -> tuple[int, int]:
    """Character range of at most max_tokens tokens, centred on the chunk and slid inside the document."""
    n = len(offsets)
    if n <= max_tokens:
        return 0, len(text)
    first = next(i for i, (_, e) in enumerate(offsets) if e > span.start)
    last = max(i for i, (s, _) in enumerate(offsets) if s < span.end) + 1
    if last - first > max_tokens:
        raise ValueError(f"chunk of {last - first} tokens does not fit a {max_tokens}-token window")
    ws = min(max((first + last - max_tokens) // 2, 0), n - max_tokens)
    we = ws + max_tokens
    start = offsets[ws][0] if ws > 0 else 0
    end = offsets[we - 1][1] if we < n else len(text)
    return min(start, span.start), max(end, span.end)


def build_prompt(doc_text: str, span: Span, window: tuple[int, int]) -> str:
    return PROMPT_TEMPLATE.format(doc=doc_text[window[0] : window[1]], chunk=doc_text[span.start : span.end])


def contextual_texts(texts: Sequence[str], contexts: Sequence[str | None]) -> list[str]:
    """'context\\n\\nchunk' per chunk; an empty context leaves the chunk unchanged, a missing one is an error."""
    if len(texts) != len(contexts):
        raise ValueError(f"{len(contexts)} contexts for {len(texts)} chunks")
    out = []
    for i, (t, c) in enumerate(zip(texts, contexts, strict=True)):
        if c is None:
            raise ValueError(f"no context for chunk {i}")
        c = c.strip()
        out.append(f"{c}\n\n{t}" if c else t)
    return out


def cache_key(model: str, revision: str, template: str, settings: Mapping, spans: Sequence[Span],
              texts: Sequence[str]) -> str:
    """Everything that determines the generated contexts."""
    text_hash = hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
    payload = json.dumps([model, revision, template, dict(settings), [(s.doc_id, s.start, s.end) for s in spans],
                          text_hash], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def non_turkish(text: str) -> bool:
    """True if the text contains a non-Latin letter (e.g. a drift into Chinese). Latin letters with any
    diacritic pass: corpus titles such as 'Café' or 'São Paulo' are legitimate."""
    return any(ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN") for ch in text)
