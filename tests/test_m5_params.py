"""selection.json m5_config_params must let M5 rebuild the chosen config on the test corpus (M4 T8 review L4)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from run_m4 import m5_params  # noqa: E402

BASE = {"top_n": 50, "pool_k": 100, "rrf_k": 60}
CTX = {"generation": {"fingerprint": {"model": "Qwen/Qwen3-4B-AWQ", "revision": "abc", "max_new_tokens": 128,
                                      "temperature": 0.0, "prompts_sha256": "p"}},
       "prompt_template_sha256": "t"}


def test_contextual_choice_records_generator_and_full_model_ids():
    p = m5_params("hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3", BASE, "sub", CTX)
    assert p["top_n"] == 50 and p["pool_k"] == 100 and p["rrf_k"] == 60
    assert p["pool"] == ["ctx-bm25-lemma", "ctx:intfloat/multilingual-e5-large"]
    assert p["context_generator"] == {"model": "Qwen/Qwen3-4B-AWQ", "revision": "abc", "max_new_tokens": 128,
                                      "temperature": 0.0, "prompt_template_sha256": "t"}
    assert p["selected_on_corpus"] == "sub"
    assert "late_window" not in p and "corpus" not in p


def test_late_choice_records_window_and_no_generator():
    p = m5_params("hybrid:bm25-lemma+late-e5+rerank:BAAI/bge-reranker-v2-m3", BASE, "sub", CTX)
    assert p["pool"] == ["bm25-lemma", "late:intfloat/multilingual-e5-large"]
    assert p["late_window"] == 512
    assert "context_generator" not in p


def test_base_choice_is_plain():
    p = m5_params("hybrid:bm25-lemma+e5+rerank:BAAI/bge-reranker-v2-m3", BASE, "sub", CTX)
    assert p["pool"] == ["bm25-lemma", "intfloat/multilingual-e5-large"]
    assert "late_window" not in p and "context_generator" not in p
