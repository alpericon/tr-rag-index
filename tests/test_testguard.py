"""One-shot test-set guard (PLAN-M5 T1)."""
import json
import subprocess

import pytest

from trrag.eval.testguard import TestGuardError, assert_not_complete, assert_test_only, open_test_run


class FakeGit:
    def __init__(self, head="abc123", dirty=(), untracked=(), tag="abc123"):
        self.head, self.dirty, self.untracked, self.tag = head, list(dirty), list(untracked), tag

    def __call__(self, *args):
        if args[:2] == ("rev-parse", "HEAD"):
            return self.head + "\n"
        if args[:2] == ("rev-parse", "m5-prereg^{commit}"):
            if self.tag is None:
                raise subprocess.CalledProcessError(128, ["git", *args])
            return self.tag + "\n"
        if args[0] == "status":
            assert "--untracked-files=normal" in args
            return "".join(f" M {p}\n" for p in self.dirty) + "".join(f"?? {p}\n" for p in self.untracked)
        raise AssertionError(args)


@pytest.fixture
def paths(tmp_path):
    plan = tmp_path / "PLAN-M5.md"
    plan.write_text("plan", encoding="utf-8")
    return tmp_path / "results" / "m5" / "TEST_RUN.json", plan


def test_refuses_without_the_explicit_flag(paths):
    record, plan = paths
    with pytest.raises(TestGuardError, match="TRRAG_TEST_RUN"):
        open_test_run(record, plan, env={}, git=FakeGit())
    assert not record.exists()


def test_refuses_a_dirty_tree_but_ignores_m5_results(paths):
    record, plan = paths
    with pytest.raises(TestGuardError, match="uncommitted"):
        open_test_run(record, plan, env={"TRRAG_TEST_RUN": "1"}, git=FakeGit(dirty=["src/trrag/x.py"]))
    info = open_test_run(record, plan, env={"TRRAG_TEST_RUN": "1"},
                         git=FakeGit(dirty=["results/m5/rq2/a.jsonl"]))
    assert info["commit"] == "abc123"


def test_refuses_untracked_files_outside_the_allowed_results(paths):
    record, plan = paths
    env = {"TRRAG_TEST_RUN": "1"}
    with pytest.raises(TestGuardError, match="uncommitted"):
        open_test_run(record, plan, env=env, git=FakeGit(untracked=["scripts/sitecustomize.py"]))
    open_test_run(record, plan, env=env,
                  git=FakeGit(untracked=["results/m5/", "results/m5_test_d1.md", "results/m5_phase2.md"]))


def test_first_open_must_be_the_frozen_tag(paths):
    record, plan = paths
    env = {"TRRAG_TEST_RUN": "1"}
    with pytest.raises(TestGuardError, match="m5-prereg"):
        open_test_run(record, plan, env=env, git=FakeGit(tag=None))
    with pytest.raises(TestGuardError, match="m5-prereg"):
        open_test_run(record, plan, env=env, git=FakeGit(tag="other"))
    assert not record.exists()


def test_inputs_are_hashed_on_first_open_and_rechecked(paths, tmp_path):
    record, plan = paths
    env = {"TRRAG_TEST_RUN": "1"}
    ctx = tmp_path / "contexts_full.jsonl"
    ctx.write_text("a\n", encoding="utf-8")
    open_test_run(record, plan, env=env, git=FakeGit(), inputs=[ctx])
    assert len(json.loads(record.read_text(encoding="utf-8"))["inputs"]["contexts_full.jsonl"]) == 64
    open_test_run(record, plan, env=env, git=FakeGit(), inputs=[ctx])
    ctx.write_text("b\n", encoding="utf-8")
    with pytest.raises(TestGuardError, match="contexts_full"):
        open_test_run(record, plan, env=env, git=FakeGit(), inputs=[ctx])


def test_first_open_records_commit_and_plan_hash(paths):
    record, plan = paths
    open_test_run(record, plan, env={"TRRAG_TEST_RUN": "1"}, git=FakeGit())
    r = json.loads(record.read_text(encoding="utf-8"))
    assert r["commit"] == "abc123" and len(r["plan_sha256"]) == 64 and r["opened_at"]


def test_later_opens_must_use_the_same_commit(paths):
    record, plan = paths
    env = {"TRRAG_TEST_RUN": "1"}
    open_test_run(record, plan, env=env, git=FakeGit())
    open_test_run(record, plan, env=env, git=FakeGit())  # same commit: fine (resume)
    with pytest.raises(TestGuardError, match="commit"):
        open_test_run(record, plan, env=env, git=FakeGit(head="def456"))
    r = json.loads(record.read_text(encoding="utf-8"))
    r["approved_commits"] = [{"commit": "def456", "why": "crash fix", "approved_by": "alper"}]
    record.write_text(json.dumps(r), encoding="utf-8")
    assert open_test_run(record, plan, env=env, git=FakeGit(head="def456"))["commit"] == "def456"


def test_plan_change_is_refused(paths):
    record, plan = paths
    env = {"TRRAG_TEST_RUN": "1"}
    open_test_run(record, plan, env=env, git=FakeGit())
    plan.write_text("plan, edited after seeing results", encoding="utf-8")
    with pytest.raises(TestGuardError, match="plan"):
        open_test_run(record, plan, env=env, git=FakeGit())


def test_completed_output_is_never_overwritten(tmp_path):
    summary = tmp_path / "x.summary.json"
    assert_not_complete(summary)
    summary.write_text("{}", encoding="utf-8")
    with pytest.raises(TestGuardError, match="already"):
        assert_not_complete(summary)


def test_test_only_rejects_dev_questions():
    split = {"dev": ["a"], "test": ["b", "c"]}
    assert_test_only(["b#0", "c#1"], split)
    with pytest.raises(ValueError):
        assert_test_only(["b#0", "a#1"], split)


def test_load_split_test_needs_the_guard(monkeypatch):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import run_m2

    monkeypatch.delenv("TRRAG_TEST_RUN", raising=False)
    with pytest.raises(TestGuardError, match="TRRAG_TEST_RUN"):
        run_m2.load_split("test")
    with pytest.raises(ValueError):
        run_m2.load_split("train")


def test_inputs_are_keyed_by_name_and_unknown_inputs_refused(paths, tmp_path):
    record, plan = paths
    env = {"TRRAG_TEST_RUN": "1"}
    ctx = tmp_path / "contexts_full.jsonl"
    ctx.write_text("a\n", encoding="utf-8")
    open_test_run(record, plan, env=env, git=FakeGit(), inputs=[ctx])
    ctx.write_text("b\n", encoding="utf-8")
    other_spelling = tmp_path / "." / "contexts_full.jsonl"
    with pytest.raises(TestGuardError, match="contexts_full"):
        open_test_run(record, plan, env=env, git=FakeGit(), inputs=[other_spelling])
    extra = tmp_path / "new.jsonl"
    extra.write_text("x", encoding="utf-8")
    with pytest.raises(TestGuardError, match="new.jsonl"):
        open_test_run(record, plan, env=env, git=FakeGit(), inputs=[extra])
