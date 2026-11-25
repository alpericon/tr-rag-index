"""Turkish text helpers for sparse retrieval (PLAN-M2 T2): lowercasing, tokens, stems and lemmas."""
import logging
import re
from collections.abc import Callable

_WORD = re.compile(r"\w+")


def tr_lower(text: str) -> str:
    """Turkish lowercase: I -> ı and İ -> i before str.lower() (which would give i and i + combining dot)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def words(text: str) -> list[str]:
    return _WORD.findall(tr_lower(text))


class Lemmatizer:
    """Maps each word to one lemma, analysing every distinct word form once.

    `parse(word) -> list of lemma strings` (empty if unknown). Choice among several lemmas: Turkish-lowercase,
    deduplicate, then longest, then alphabetical (the shortest
    over-conflates: türkiye -> türki, yazdı -> yaz instead of yazmak; M2 review). An unknown word is kept as it is.
    """

    def __init__(self, parse: Callable[[str], list[str]]):
        self._parse = parse
        self._cache: dict[str, str] = {}

    def lemma(self, word: str) -> str:
        if word not in self._cache:
            options = sorted({tr_lower(x) for x in self._parse(word)}, key=lambda x: (-len(x), x))
            self._cache[word] = options[0] if options else word
        return self._cache[word]

    def __call__(self, text: str) -> list[str]:
        return [self.lemma(w) for w in words(text)]


def _zeyrek_parse() -> Callable[[str], list[str]]:
    import zeyrek

    logging.getLogger("zeyrek").setLevel(logging.ERROR)
    analyzer = zeyrek.MorphAnalyzer()
    # MorphAnalyzer.lemmatize tokenizes with NLTK punkt (an extra download); words are already split here,
    # so the single-word parser is used directly.
    return lambda w: [a.dict_item.lemma for a in analyzer._parse(w)]


def make_analyzer(name: str) -> Callable[[str], list[str]]:
    if name == "raw":
        return words
    if name == "stem":
        import Stemmer

        stemmer = Stemmer.Stemmer("turkish")
        return lambda text: stemmer.stemWords(words(text))
    if name == "lemma":
        return Lemmatizer(_zeyrek_parse())
    raise ValueError(f"unknown analyzer {name!r} (raw, stem, lemma)")
