"""M6: build docs/report.md and the README summary block from the committed results (PLAN-M6 T2).

  python scripts/build_report.py           # write docs/report.md and refresh README.md's gen:summary block
  python scripts/build_report.py --check   # regenerate in memory; exit 1 and show the diff if anything is stale

Reads only results/ (trrag.report); never runs anything that needs the test guard.
"""
import argparse
import difflib
import sys
from pathlib import Path

from trrag import report as R

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- gen:summary -->", "<!-- /gen:summary -->"


def splice(readme: str, block: str) -> str:
    """Replace what is between the gen:summary markers; the rest of the README is hand-written."""
    if readme.count(BEGIN) != 1 or readme.count(END) != 1 or readme.index(BEGIN) > readme.index(END):
        raise ValueError(f"README.md needs exactly one {BEGIN} ... {END} block")
    head, rest = readme.split(BEGIN)
    _, tail = rest.split(END)
    return f"{head}{BEGIN}\n{block.strip()}\n{END}{tail}"


def outputs(root: Path, res: dict) -> dict[Path, str]:
    """{path: content} of every generated file."""
    values = R.values(res)
    report = R.render((root / "docs" / "report.tmpl.md").read_text(encoding="utf-8"), values)
    summary_tmpl = (root / "docs" / "readme_summary.tmpl.md").read_text(encoding="utf-8")
    summary = R.render(summary_tmpl, {k: values[k] for k in R.placeholders(summary_tmpl)})
    readme = root / "README.md"
    return {root / "docs" / "report.md": report,
            readme: splice(readme.read_text(encoding="utf-8"), summary)}


def check(root: Path, res: dict) -> dict[Path, str]:
    """{path: unified diff} of every generated file that differs from what is on disk."""
    stale = {}
    for path, want in outputs(root, res).items():
        have = path.read_text(encoding="utf-8") if path.exists() else ""
        if have != want:
            stale[path] = "".join(difflib.unified_diff(have.splitlines(True), want.splitlines(True),
                                                       f"{path.name} (on disk)", f"{path.name} (generated)"))
    return stale


def write(root: Path, res: dict) -> None:
    for path, text in outputs(root, res).items():
        path.write_text(text, encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed files instead of writing")
    a = ap.parse_args()
    res = R.load(ROOT)
    if a.check:
        stale = check(ROOT, res)
        for diff in stale.values():
            sys.stdout.write(diff)
        if stale:
            raise SystemExit(f"stale: {', '.join(p.name for p in stale)} (run scripts/build_report.py)")
        print("report and README are current")
    else:
        write(ROOT, res)
        print("wrote docs/report.md and README.md's summary block")


if __name__ == "__main__":
    main()
