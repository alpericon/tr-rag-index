"""One-shot test-set guard (PLAN-M5 T1, design §3: the test set is run once).

Test questions are read only with TRRAG_TEST_RUN=1, from a clean tree (untracked files too; the m5 results aside).
The first read must be at the frozen tag m5-prereg; its commit, the plan hash and the hashes of git-ignored inputs
are recorded (results/m5/TEST_RUN.json) and later reads must match them. A later commit is accepted only
when it is listed in the record's `approved_commits` (a crash fix Alper approved, with its reason). A completed
run's output is never overwritten.
"""
import hashlib
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

ALLOWED_DIRTY = ("results/m5/", "results/m5_test_d1.md", "results/m5_phase2.md")
FROZEN_TAG = "m5-prereg"


class TestGuardError(RuntimeError):
    __test__ = False  # not a pytest test class


def git_cmd(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def open_test_run(record: Path, plan: Path, env: Mapping[str, str], git: Callable[..., str] = git_cmd,
                  inputs: Sequence[Path] = (), tag: str = FROZEN_TAG) -> dict:
    """`inputs` are git-ignored files the run reads (the full-corpus contexts): hashed on the first open and
    re-checked on every later one."""
    if env.get("TRRAG_TEST_RUN") != "1":
        raise TestGuardError("test questions are read only with TRRAG_TEST_RUN=1 (PLAN-M5 T8)")
    status = git("status", "--porcelain", "--untracked-files=normal")
    dirty = [p for p in (line[3:] for line in status.splitlines() if line.strip()) if not p.startswith(ALLOWED_DIRTY)]
    if dirty:
        raise TestGuardError(f"uncommitted or untracked changes, the test run must come from a commit: {dirty[:5]}")
    commit = git("rev-parse", "HEAD").strip()
    plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
    input_sha = {p.name: _sha256(p) for p in inputs}  # by name: the same file read from WSL or Windows
    if not record.exists():
        try:
            frozen = git("rev-parse", f"{tag}^{{commit}}").strip()
        except subprocess.CalledProcessError:
            frozen = None
        if frozen != commit:
            raise TestGuardError(f"the first test read must be at the frozen tag {tag} (PLAN-M5 T7); "
                                 f"HEAD is {commit[:8]}, {tag} is {frozen[:8] if frozen else 'missing'}")
        info = {"commit": commit, "plan_sha256": plan_sha, "inputs": input_sha,
                "opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "approved_commits": []}
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        return info
    info = json.loads(record.read_text(encoding="utf-8"))
    if info["plan_sha256"] != plan_sha:
        raise TestGuardError("the plan file changed after the test run started")
    recorded = info.get("inputs", {})
    changed = [p for p, h in input_sha.items() if recorded.get(p) != h]  # an unrecorded input is refused too
    if changed:
        raise TestGuardError(f"inputs changed after the test run started: {changed}")
    allowed = {info["commit"], *(a["commit"] for a in info.get("approved_commits", []))}
    if commit not in allowed:
        raise TestGuardError(f"HEAD {commit[:8]} is not the test-run commit {info['commit'][:8]} "
                             "nor an approved one (TEST_RUN.json approved_commits)")
    return info | {"commit": commit}


def assert_not_complete(summary: Path) -> None:
    if summary.exists():
        raise TestGuardError(f"{summary} already exists: a completed test run is never rerun or overwritten")


def assert_test_only(qids: Sequence[str], split: Mapping[str, Sequence[str]]) -> None:
    test_docs = set(split["test"])
    stray = [q for q in qids if q.split("#")[0] not in test_docs]
    if stray:
        raise ValueError(f"non-test questions in a test run: {stray[:5]}")
