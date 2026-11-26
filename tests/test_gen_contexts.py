"""Generation order (M4 cost-gate diagnosis): documents by ascending prompt length, each kept together."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from gen_contexts import order_by_doc_length  # noqa: E402


def test_documents_sorted_by_their_longest_prompt_and_kept_together():
    rows = [{"id": 1, "doc_id": "a", "prompt": "x" * 50}, {"id": 2, "doc_id": "a", "prompt": "x" * 90},
            {"id": 3, "doc_id": "b", "prompt": "x" * 10}, {"id": 4, "doc_id": "b", "prompt": "x" * 20},
            {"id": 5, "doc_id": "c", "prompt": "x" * 95}, {"id": 6, "doc_id": "d", "prompt": "x" * 20}]
    assert [r["id"] for r in order_by_doc_length(rows)] == [3, 4, 6, 1, 2, 5]  # ties keep file order
