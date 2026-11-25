"""Write data/splits/ragturk_wiki.json: the article-level dev/test split (PLAN-M0 T4).

Usage: uv run python scripts/make_split.py
"""
import json
from pathlib import Path

from trrag.data.corpus import load_ragturk
from trrag.data.split import split_docs, split_questions

SEED = 20261125
DEV_FRAC = 0.2
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    docs, _, questions = load_ragturk()
    split = split_docs(docs, seed=SEED, dev_frac=DEV_FRAC)
    by = split_questions(questions, split)
    out = ROOT / "data" / "splits" / "ragturk_wiki.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": SEED,
        "dev_frac": DEV_FRAC,
        "n_docs": {k: len(v) for k, v in split.items()},
        "n_questions": {k: len(v) for k, v in by.items()},
        **split,
    }
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"docs {payload['n_docs']}, questions {payload['n_questions']} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
