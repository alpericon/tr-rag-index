"""Turkish text helpers for BM25 (PLAN-M2 T2)."""
import pytest

from trrag.text import Lemmatizer, make_analyzer, tr_lower, words


def test_tr_lower_handles_dotted_and_dotless_i():
    assert tr_lower("İSTANBUL ILIK") == "istanbul ılık"
    assert "İ".lower() != "i"  # why tr_lower exists: Python gives "i" + combining dot


def test_words_split_on_punctuation_and_apostrophes():
    assert words("Ankara'nın nüfusu, 5 milyon!") == ["ankara", "nın", "nüfusu", "5", "milyon"]


def test_raw_analyzer_is_words():
    assert make_analyzer("raw")("Kitaplarımızdan bahsetti.") == ["kitaplarımızdan", "bahsetti"]


def test_stem_analyzer_conflates_inflections():
    stem = make_analyzer("stem")
    assert stem("Kitaplarımızdan") == stem("kitap") == ["kitap"]
    assert stem("İstanbul'da") == ["istanbul", "da"]


def test_lemmatizer_caches_each_word_form_once():
    calls = []

    def parse(w):
        calls.append(w)
        return {"evler": ["Ev", "ev"], "gitti": ["gitmek"]}.get(w, [])

    lem = Lemmatizer(parse)
    assert lem("Evler gitti evler xyz") == ["ev", "gitmek", "ev", "xyz"]  # unknown word kept as is
    assert calls == ["evler", "gitti", "xyz"]


def test_lemma_choice_is_the_longest_option():
    # Review (M2 T1–T5) MEDIUM 3: the shortest lemma over-conflates (türkiye -> türki, yazdı -> yaz).
    lem = Lemmatizer(lambda w: ["yüzyıl", "yüz", "Yüz"])
    assert lem("yüzyılda") == ["yüzyıl"]  # lowercase, dedupe, then longest, then alphabetical
    lem = Lemmatizer(lambda w: ["yaz", "yazmak"])
    assert lem("yazdı") == ["yazmak"]


def test_unknown_analyzer_name():
    with pytest.raises(ValueError):
        make_analyzer("snowball")


@pytest.mark.slow
def test_real_zeyrek_lemma():
    lemma = make_analyzer("lemma")
    assert lemma("kitaplarımızdan gitmeyecekmişsiniz") == ["kitap", "gitmek"]
