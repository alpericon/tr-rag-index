"""M6: the report figures, from the same values as the report tables (PLAN-M6 T3).

  python scripts/make_figures.py   # writes docs/figures/*.png

Colors are the dataviz reference palette (categorical slots 1-3 validate all-pairs for colorblind readers) and
every series is also named by a legend or a direct label. PNG bytes depend on the matplotlib version, so the
files are not byte-checked; their data comes from trrag.report, which tests/test_report.py checks.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from trrag import report as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DECISION_COLOR = {"recommended": BLUE, "significant, below threshold": ORANGE, "not significant": GRAY,
                  "harmful": "#ec4647"}
FIGURES = ["primary_claims.png", "rq1_chunking.png", "pipelines_hit.png", "phase2_accuracy.png"]

plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.dpi": 150})


def _frame(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def primary_claims(res, path):
    rows = R.fig_primary(res)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _frame(ax)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.axvline(2, color=MUTED, linewidth=1, linestyle="--")
    ax.set_ylim(-1.1, len(rows) - 0.5)
    ax.text(2.1, -0.85, "decision threshold +2", color=MUTED, fontsize=8)
    seen = set()
    for y, (name, diff, (lo, hi), label) in enumerate(rows):
        c = DECISION_COLOR[label]
        ax.plot([lo, hi], [y, y], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(diff, y, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=None if label in seen else label)
        seen.add(label)
        ax.text(hi + 0.25, y, R.signed(diff), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(rows)), R.fig_primary_labels(res)[::-1])
    ax.set_xlabel("Δ in points, candidate − reference (95% CI)")
    ax.set_title("Pre-registered claims on the D1 test set")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rq1_chunking(res, path):
    data = R.fig_rq1(res)
    chunkings = [c for c, _ in next(iter(data.values()))][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _frame(ax)
    for (retriever, points), c in zip(data.items(), (BLUE, ORANGE), strict=True):
        v = dict(points)
        ax.plot([v[k] for k in chunkings], range(len(chunkings)), "o", color=c, markersize=8, label=retriever,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_yticks(range(len(chunkings)), chunkings)
    ax.set_xlabel("answer@512 (%)")
    ax.set_title("RQ1: answer in the 512-token context, by chunking")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pipelines_hit(res, path):
    rows = R.fig_pipelines(res)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _frame(ax)
    vals = [v for _, v in rows]
    ax.plot(vals, range(len(rows)), "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    for y, v in enumerate(vals):
        ax.text(v + 0.25, y, f"{v:.2f}", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=8)
    ax.set_xlim(min(vals) - 1, max(vals) + 1.5)
    ax.set_xlabel("hit@512 (%)")
    fig.suptitle("From dense retrieval to full pipelines (hit@512)", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def phase2_accuracy(res, path):
    rows = R.fig_phase2(res)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    _frame(ax, "y")
    w = 0.38
    for i, (label, c) in enumerate((("FACTUAL", BLUE), ("INTERPRETATION", ORANGE))):
        xs = [j + (i - 0.5) * w for j in range(len(rows))]
        vals = [r[1 + i] for r in rows]
        ax.bar(xs, vals, width=w, color=c, label=label, edgecolor="white", linewidth=2)
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(0, 100)
    ax.set_ylabel("judge accuracy (%)")
    ax.set_title("Phase 2: answer accuracy by question category")
    ax.legend(frameon=False, loc="upper left", fontsize=8, ncols=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw(res: dict, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in zip(FIGURES, (primary_claims, rq1_chunking, pipelines_hit, phase2_accuracy), strict=True):
        fn(res, out / name)
        paths.append(out / name)
    return paths


if __name__ == "__main__":
    for p in draw(R.load(ROOT), ROOT / "docs" / "figures"):
        print(f"wrote {p.relative_to(ROOT)}")
