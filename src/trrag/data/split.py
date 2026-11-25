"""Article-level dev/test split. Retrieval always searches the whole corpus; the split only decides which
questions are used for tuning (dev) and which are held out for the single final run (test)."""
import random


def split_docs(doc_ids, seed: int, dev_frac: float = 0.2) -> dict[str, list[str]]:
    ids = sorted(set(doc_ids))
    random.Random(seed).shuffle(ids)
    n_dev = round(len(ids) * dev_frac)
    return {"dev": sorted(ids[:n_dev]), "test": sorted(ids[n_dev:])}


def split_questions(questions, split: dict[str, list[str]]) -> dict[str, list]:
    where = {d: name for name, ids in split.items() for d in ids}
    out: dict[str, list] = {name: [] for name in split}
    for q in questions:
        out[where[q.doc_id]].append(q)
    return out
