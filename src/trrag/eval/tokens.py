"""Reference tokenizer for context budgets: Qwen3-4B's tokenizer (the Phase 2 answer generator)."""
from functools import cache
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
QWEN_TOKENIZER = ROOT / "data" / "raw" / "tokenizer" / "tokenizer.json"


@cache
def _qwen() -> Tokenizer:
    return Tokenizer.from_file(str(QWEN_TOKENIZER))


def qwen_token_offsets():
    """Return a function text -> [(char_start, char_end), ...], one pair per token, no special tokens."""
    tok = _qwen()

    def offsets(text: str) -> list[tuple[int, int]]:
        if not text:
            return []
        return list(tok.encode(text, add_special_tokens=False).offsets)

    return offsets
