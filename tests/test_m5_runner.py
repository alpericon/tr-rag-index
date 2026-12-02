"""The M2–M4 runners on the test split (PLAN-M5 T2): same code, test questions, never overwrite."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_m2  # noqa: E402
import run_m4  # noqa: E402

from trrag.eval.testguard import TestGuardError  # noqa: E402


def test_dev_is_the_default_split():
    assert run_m2.SPLIT == "dev"


def test_test_split_never_overwrites_a_finished_run(tmp_path, monkeypatch):
    summary = tmp_path / "x.summary.json"
    summary.write_text("{}", encoding="utf-8")
    run_m2.guard_output(summary)  # dev: reruns are allowed, as in M2–M4
    monkeypatch.setattr(run_m2, "SPLIT", "test")
    with pytest.raises(TestGuardError):
        run_m2.guard_output(summary)
    run_m2.guard_output(tmp_path / "new.summary.json")


def test_test_split_uses_the_full_corpus_and_the_dev_late_choice(monkeypatch):
    monkeypatch.setattr(run_m2, "SPLIT", "test")
    monkeypatch.setattr(run_m4, "SMOKE", False)
    assert run_m4.corpus_mode() == "full"
    assert run_m4.late_choice() == "late-e5"


def test_planned_runs_cover_every_pre_registered_pair():
    import run_m5

    from trrag.m5 import C0, C1, C2, C3, FAMILIES, RERANK_CTX

    planned = run_m5.planned_runs()
    assert len(planned) == len(set(planned))
    needed = {k for f in FAMILIES.values() for p in f["pairs"] for k in p}
    assert needed <= set(planned)
    pipe = {k[2] for k in planned if k[0] == "rq4-pipeline"}
    assert pipe == {C0, C1, C2, C3, RERANK_CTX}
