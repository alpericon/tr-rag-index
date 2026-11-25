"""Reference tokenizer (Qwen3) offsets; skipped until scripts/download_data.py has run."""
import pytest

from trrag.eval import tokens

pytestmark = pytest.mark.skipif(not tokens.QWEN_TOKENIZER.exists(), reason="run scripts/download_data.py")


def test_offsets_are_char_offsets_into_the_input():
    text = "Ankara, Türkiye'nin başkentidir. Şehir İç Anadolu'dadır."
    offs = tokens.qwen_token_offsets()(text)
    assert offs[0][0] == 0 and offs[-1][1] == len(text)
    assert all(a <= b for a, b in offs)
    assert all(offs[i][1] <= offs[i + 1][0] for i in range(len(offs) - 1))
    assert "".join(text[a:b] for a, b in offs) == text


def test_empty_text():
    assert tokens.qwen_token_offsets()("") == []
