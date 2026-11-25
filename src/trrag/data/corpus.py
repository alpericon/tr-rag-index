"""Load the whole RAGTurk Wikipedia corpus from data/raw (after scripts/download_data.py)."""
from pathlib import Path

from trrag.data.ragturk import load_article

ROOT = Path(__file__).resolve().parents[3]
RAGTURK_DIR = ROOT / "data" / "raw" / "ragturk" / "formal_5k" / "dataset" / "json"


def load_ragturk(directory: Path = RAGTURK_DIR):
    """Return (docs, chunks, questions), each sorted by id; doc ids must be unique."""
    docs, chunks, questions = {}, [], []
    for path in sorted(directory.glob("*.json")):
        doc, cs, qs = load_article(path)
        if doc.doc_id in docs:
            raise ValueError(f"duplicate doc_id {doc.doc_id} ({path.name})")
        docs[doc.doc_id] = doc
        chunks += cs
        questions += qs
    return docs, chunks, questions
