"""M6 figures (PLAN-M6 T3): a smoke test that every figure is drawn from the committed results."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
pytest.importorskip("matplotlib")
import make_figures  # noqa: E402

from trrag import report as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_all_figures_are_written(tmp_path):
    paths = make_figures.draw(R.load(ROOT), tmp_path)
    assert sorted(p.name for p in paths) == sorted(make_figures.FIGURES)
    assert all(p.stat().st_size > 10_000 and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in paths)
