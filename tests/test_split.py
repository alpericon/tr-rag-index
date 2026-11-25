"""Article-level dev/test split (PLAN-M0 T4)."""
from trrag.data.split import split_docs, split_questions
from trrag.data.types import Question

DOCS = [f"doc{i:04d}" for i in range(1000)]


def test_deterministic():
    assert split_docs(DOCS, seed=20261125) == split_docs(DOCS, seed=20261125)


def test_order_of_input_does_not_matter():
    assert split_docs(DOCS, seed=7) == split_docs(list(reversed(DOCS)), seed=7)


def test_seed_changes_split():
    assert split_docs(DOCS, seed=1)["dev"] != split_docs(DOCS, seed=2)["dev"]


def test_disjoint_and_complete():
    s = split_docs(DOCS, seed=20261125)
    assert not set(s["dev"]) & set(s["test"])
    assert set(s["dev"]) | set(s["test"]) == set(DOCS)


def test_dev_fraction():
    s = split_docs(DOCS, seed=20261125, dev_frac=0.2)
    assert abs(len(s["dev"]) - 200) <= 1
    s = split_docs([f"d{i}" for i in range(2790)], seed=20261125, dev_frac=0.2)
    assert abs(len(s["dev"]) - 558) <= 1


def test_sorted_output():
    s = split_docs(DOCS, seed=3)
    assert s["dev"] == sorted(s["dev"]) and s["test"] == sorted(s["test"])


def test_questions_follow_their_article():
    s = split_docs(DOCS[:10], seed=5)
    qs = [Question(f"{d}#q{i}", d, "?", "!", "FACTUAL", ()) for d in DOCS[:10] for i in range(3)]
    by = split_questions(qs, s)
    assert {q.doc_id for q in by["dev"]} == set(s["dev"])
    assert {q.doc_id for q in by["test"]} == set(s["test"])
    assert len(by["dev"]) + len(by["test"]) == len(qs)
