"""M6 report values (PLAN-M6 T1). Every number in docs/report.md and in the README summary comes from here.

Sources, all committed under results/:
- the paired tables of results/m5_test_d1.md and results/m5_phase2.md, written by the M5 report from the jsonl
  records. Recomputing their pure-Python bootstrap takes about half an hour, so they are read, not recomputed;
  tests/test_report.py recomputes every column that does not depend on the bootstrap from the records.
- the run summaries results/m5/<rq>/*.summary.json;
- the header, overlap and hand-label lines of the two M5 reports.
"""
import json
import re
from pathlib import Path

from trrag.m5 import BGE_RR, C0, C1, C2, C3, E5, FAMILIES, PRIMARY, RERANK_CTX, RQ1_CANDIDATES, S256
from trrag.retrieval.rerank import config_name

RQ_DIRS = ("rq1", "rq2", "rq3", "rq5", "rq4-ctx", "rq4-late", "rq4-pipeline")
METRIC = {"hit@512": "hit", "answer@512": "answer_in_context"}
METRIC_SLUG = {"hit": "hit", "answer_in_context": "answer"}
LABEL_EN = {"önerilir": "recommended", "anlamlı, eşiğin altında": "significant, below threshold",
            "anlamlı değil": "not significant", "zarar veriyor": "harmful"}
PRIMARY_NAME = {"rq1-bm25-raw": "RQ1 chunking (BM25)", "rq1-bge-m3": "RQ1 chunking (bge-m3)", "rq2": "RQ2 sparse",
                "rq3": "RQ3 dense", "rq5": "RQ5 reranker", "rq4-pipeline": "RQ4 C1 vs C0",
                "rq4-components": "RQ4 contextual BM25"}

# Scalars the report text cites, by key: ("paired", family, metric, candidate, reference, field),
# ("run", rq, chunking, run name, category, field), ("phase2", pipeline, judge|fact|interp),
# ("phase2_paired", table slug, candidate, reference, field) or ("meta", name).
# Candidates and references are spelled as in the M5 report tables.
_RR = "+rerank:BAAI/bge-reranker-v2-m3"


def _rq1(ret, c, field="diff"):
    return ("paired", f"rq1-{ret}", "answer_in_context", f"{c} / {ret}", f"ragturk / {ret}", field)


def _p(fam, cand, ref, metric="hit", field="diff"):
    return ("paired", fam, metric, cand, ref, field)


def _rq5(reranker, metric="hit"):
    return _p("rq5", E5 + "+rerank:" + reranker, E5, metric)


def _rq4(cand, metric="hit", field="diff"):
    return _p("rq4-pipeline", cand, "hybrid:bm25-lemma+e5" + _RR, metric, field)


SCALARS: dict[str, tuple] = {
    **{f"meta.{k}": ("meta", k) for k in (
        "n_test", "n_answer", "n_docs", "n_chunks", "n_phase2", "agreement", "kappa", "n_labels", "overlap_median",
        "ctx_hours", "n_contexts", "labels_human_pct", "labels_judge_pct", "n_primary", "n_primary_recommended")},
    "rq1.bm25.struct": _rq1("bm25-raw", "struct-256"),
    "rq1.bge.struct": _rq1("bge-m3", "struct-256"),
    "rq1.bm25.o64": _rq1("bm25-raw", "fixed-256-o64"),
    "rq1.bm25.o64.p": _rq1("bm25-raw", "fixed-256-o64", "p_holm"),
    "rq1.bm25.f1024": _rq1("bm25-raw", "fixed-1024"),
    "rq1.bge.f1024": _rq1("bge-m3", "fixed-1024"),
    "rq1.bge.f512": _rq1("bge-m3", "fixed-512"),
    "rq1.f1024.answer512": ("run", "rq1", "fixed-1024", "bm25-raw", "ALL", "answer_in_context"),
    "rq1.f1024.answer1024": ("run", "rq1", "fixed-1024", "bm25-raw", "ALL", "answer@1024"),
    "random_doc.hit": ("run", "rq2", S256, "random-doc", "ALL", "hit"),
    "rq2.lemma": _p("rq2", "bm25-lemma", "bm25-raw"),
    "rq2.stem": _p("rq2", "bm25-stem", "bm25-raw"),
    "rq2.hybrid.raw": _p("rq2", "hybrid:bm25-raw+bge-m3", "bm25-raw"),
    "rq2.hybrid.lemma": _p("rq2", "hybrid:bm25-lemma+bge-m3", "bm25-raw"),
    "rq3.e5": _p("rq3", E5, "bge-m3"),
    "rq3.qwen": _p("rq3", "Qwen/Qwen3-Embedding-0.6B", "bge-m3"),
    "rq3.mursit": _p("rq3", "newmindai/Mursit-Large-TR-Retrieval", "bge-m3"),
    "rq3.trmteb": _p("rq3", "trmteb/turkish-embedding-model", "bge-m3"),
    "rq3.hybrid": _p("rq3-hybrid", f"hybrid:bm25-lemma+{E5}", E5),
    "rq5.bge": _rq5(BGE_RR),
    "rq5.bge.answer": _rq5(BGE_RR, "answer_in_context"),
    "rq5.qwen": _rq5("Qwen/Qwen3-Reranker-0.6B"),
    "rq5.seroe_bge": _rq5("seroe/bge-reranker-v2-m3-turkish-triplet"),
    "rq5.minilm": _rq5("cross-encoder/ms-marco-MiniLM-L12-v2"),
    "rq5.seroe_qwen": _rq5("seroe/Qwen3-Reranker-0.6B-turkish-triplet"),
    "rq4.ctx_bm25": _p("rq4-components", "ctx-bm25-lemma", "bm25-lemma"),
    "rq4.ctx_bm25.answer": _p("rq4-components", "ctx-bm25-lemma", "bm25-lemma", "answer_in_context"),
    "rq4.ctx_e5": _p("rq4-components", "ctx-e5", "e5"),
    "rq4.ctx_e5.answer": _p("rq4-components", "ctx-e5", "e5", "answer_in_context"),
    "rq4.ctx_hybrid": _p("rq4-components", "hybrid:ctx-bm25-lemma+ctx-e5", "hybrid:bm25-lemma+e5"),
    "rq4.late_e5": _p("rq4-components", "late-e5", "e5"),
    "rq4.late_e5.answer": _p("rq4-components", "late-e5", "e5", "answer_in_context"),
    "rq4.late_bge": _p("rq4-components", "late-bge-m3", "bge-m3"),
    "rq4.late_bge.naive": _p("rq4-components", "late-bge-m3", "naive-mean-bge-m3"),
    "rq4.naive_bge": _p("rq4-components", "naive-mean-bge-m3", "bge-m3"),
    "rq4.ctx_hybrid.label": _p("rq4-components", "hybrid:ctx-bm25-lemma+ctx-e5", "hybrid:bm25-lemma+e5", field="label"),
    "rq4.late_e5.label": _p("rq4-components", "late-e5", "e5", field="label"),
    "rq4.c1": _rq4("hybrid:ctx-bm25-lemma+ctx-e5" + _RR),
    "rq4.c2": _rq4("hybrid:bm25-lemma+late-e5" + _RR),
    "rq4.c3": _rq4("hybrid:ctx-bm25-lemma+late-e5" + _RR),
    "rq4.rerank_ctx": _rq4(RERANK_CTX),
    "rq4.rerank_ctx.p": _rq4(RERANK_CTX, field="p_holm"),
    "c0.hit": ("run", "rq4-pipeline", S256, C0, "ALL", "hit"),
    "c0.answer": ("run", "rq4-pipeline", S256, C0, "ALL", "answer_in_context"),
    "c0.hit_fact": ("run", "rq4-pipeline", S256, C0, "FACTUAL", "hit"),
    "c0.hit_interp": ("run", "rq4-pipeline", S256, C0, "INTERPRETATION", "hit"),
    "c1.hit": ("run", "rq4-pipeline", S256, C1, "ALL", "hit"),
    "c1.answer": ("run", "rq4-pipeline", S256, C1, "ALL", "answer_in_context"),
    "rerank_ctx.hit": ("run", "rq4-pipeline", S256, RERANK_CTX, "ALL", "hit"),
    "rq5.bge.hit": ("run", "rq5", S256, config_name(E5, BGE_RR), "ALL", "hit"),
    **{f"p2.{p}": ("phase2", p, "judge") for p in ("B0", "P1", "P2", "P3")},
    "p2.B0.interp": ("phase2", "B0", "interp"),
    "p2.P3.interp": ("phase2", "P3", "interp"),
    "p2.P1.diff": ("phase2_paired", "p1-p3-vs-b0", "P1", "B0", "diff"),
    "p2.P1.p": ("phase2_paired", "p1-p3-vs-b0", "P1", "B0", "p_holm"),
    "p2.P2.diff": ("phase2_paired", "p1-p3-vs-b0", "P2", "B0", "diff"),
    "p2.P3.diff": ("phase2_paired", "p1-p3-vs-b0", "P3", "B0", "diff"),
    "p2.P3_P2.diff": ("phase2_paired", "p3-vs-p2", "P3", "P2", "diff"),
}


# ---------------------------------------------------------------- formatting


def signed(x: float) -> str:
    return f"{x:+.2f}"


def ci(bounds: tuple[float, float]) -> str:
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def pval(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


_SHORT = [("+rerank-ctx:BAAI/bge-reranker-v2-m3", "+rerank:bge-reranker-v2-m3 (reads the context)"),
          ("BAAI/bge-reranker-v2-m3", "bge-reranker-v2-m3"), ("intfloat/multilingual-e5-large", "e5"),
          ("cross-encoder/", ""), ("Qwen/", ""), ("newmindai/", ""),
          ("trmteb/turkish-embedding-model", "trmteb-turkish-embedding")]


def short(name: str) -> str:
    """A run name for the report: model ids without their org, hybrids as hybrid(a, b), rerankers after →."""
    for old, new in _SHORT:
        name = name.replace(old, new)
    name = re.sub(r"hybrid:([^+ ]+)\+([^+ ]+)", r"hybrid(\1, \2)", name)
    return name.replace("+rerank:", " → ")


# ---------------------------------------------------------------- rendering


_PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")


def placeholders(template: str) -> set[str]:
    return set(_PLACEHOLDER.findall(template))


def render(template: str, values: dict[str, str]) -> str:
    """Fill every {{key}}. A key without a value, a value the template never uses, or a stray {{ or }} is an
    error."""
    if bad := [s for s in _PLACEHOLDER.sub("", template).splitlines() if "{{" in s or "}}" in s]:
        raise ValueError(f"malformed placeholders: {bad}")
    used, missing = set(), set()

    def sub(m):
        k = m.group(1)
        if k not in values:
            missing.add(k)
            return m.group(0)
        used.add(k)
        return values[k]

    out = _PLACEHOLDER.sub(sub, template)
    if missing:
        raise KeyError(f"template keys without a value: {sorted(missing)}")
    if unused := sorted(set(values) - used):
        raise KeyError(f"values never used by the template: {unused}")
    return out


# ---------------------------------------------------------------- parsing the M5 reports


def _cells(line: str) -> list[str]:
    return [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]


def md_sections(text: str) -> dict[str, list[dict[str, str]]]:
    """Heading text -> the rows of the first table under it, as {column: cell} with bold markers removed."""
    out, heading, header = {}, None, None
    for line in text.splitlines():
        if line.startswith("#"):
            heading, header = line.lstrip("#").strip(), None
        elif not line.startswith("|"):
            header = None if heading in out else header
        elif heading is None or (heading in out and header is None):
            continue
        elif header is None:
            header = _cells(line)
            out[heading] = []
        elif not set(line.strip()) <= set("|-: "):
            out[heading].append(dict(zip(header, _cells(line), strict=True)))
    return out


def _paired_row(c: dict[str, str]) -> dict:
    lo, hi = (float(x) for x in c["95% CI"].strip("[]").split(","))
    return {"candidate": c["Candidate"], "reference": c["Reference"], "n": int(c["n"]), "wins": int(c["wins"]),
            "losses": int(c["losses"]), "diff": float(c["Δ (points)"]), "ci": (lo, hi), "p": float(c["p"]),
            "p_holm": float(c["p (Holm)"]), "label": c["Decision"]}


_FAMILY_HEADING = re.compile(r"^(?P<fam>[\w-]+): paired (?P<metric>\S+) \(Holm within this table\)$")
_PHASE2_HEADING = re.compile(r"^Paired judge accuracy, (?P<title>.+) \(Holm within this table\)$")


def paired_tables(text: str) -> dict[tuple[str, str], list[dict]]:
    """(family, metric) -> rows of the M5 test report's paired tables, in the report's order."""
    return {(m["fam"], METRIC[m["metric"]]): [_paired_row(r) for r in rows]
            for h, rows in md_sections(text).items() if (m := _FAMILY_HEADING.match(h))}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _phase2(text: str) -> dict:
    sec = md_sections(text)
    pipes = next(rows for h, rows in sec.items() if h.startswith("M5 Phase 2"))
    m = re.search(r"(\d+) answers: agreement (\d+\.\d+)%, Cohen's kappa (-?\d\.\d+)", text)
    return {"pipelines": {r["Pipeline"]: r for r in pipes},
            "paired": {_slug(m2["title"]): [_paired_row(r) for r in rows]
                       for h, rows in sec.items() if (m2 := _PHASE2_HEADING.match(h))},
            "labels": sec["Judge vs hand labels"], "n_labels": int(m[1]), "agreement": float(m[2]),
            "kappa": float(m[3]), "n_questions": int(re.search(r"^(\d+) questions", text, re.M)[1])}


def _overlap(text: str) -> dict:
    """The lexical-overlap halves; rows follow the primary keys in order, so each row gets its rq back."""
    keys = list(dict.fromkeys(k for _, p in PRIMARY for k in p))
    rows = next(r for h, r in md_sections(text).items() if h.startswith("Lexical overlap halves"))
    if len(rows) != len(keys):
        raise ValueError(f"overlap table has {len(rows)} rows, expected {len(keys)}")
    out = []
    for k, r in zip(keys, rows, strict=True):
        if r["Run"] != display(k):
            raise ValueError(f"overlap row {r['Run']!r} is not {display(k)!r}")
        lo, hi = r["low-overlap hit@512"], r["high-overlap hit@512"]
        out.append({"rq": k[0], "run": r["Run"], "low": float(lo.split()[0]), "high": float(hi.split()[0])})
    med = float(re.search(r"Median word-Jaccard overlap (\d\.\d+)", text)[1])
    return {"median": med, "rows": out}


def display(key: tuple[str, str, str]) -> str:
    """How the M5 report spells a run key (run_m5.fmt)."""
    rq, c, n = key
    return f"{c} / {n}" if rq == "rq1" else n


def summary_files(d: Path) -> list[Path]:
    """The run summaries of one results dir, sorted by file name as a string (Windows paths compare case-blind)."""
    return sorted(d.glob("*.summary.json"), key=lambda p: p.name)


def load(root: Path) -> dict:
    """Everything the report reads, from the committed result files under root/results."""
    test_md = (root / "results" / "m5_test_d1.md").read_text(encoding="utf-8")
    phase2_md = (root / "results" / "m5_phase2.md").read_text(encoding="utf-8")
    summaries = {}
    for rq in RQ_DIRS:
        for p in summary_files(root / "results" / "m5" / rq):
            s = json.loads(p.read_text(encoding="utf-8"))
            summaries[(rq, s["meta"]["chunking"], s["meta"]["retriever"])] = s
    m = re.search(r"Test: (\d+) questions; answer@512 eligible: (\d+)\. Corpus: D1, all ([\d,]+) documents", test_md)
    n_chunks = {s["meta"]["n_chunks"] for k, s in summaries.items() if k[1] == "struct-256" and "n_chunks" in s["meta"]}
    if len(n_chunks) != 1:
        raise ValueError(f"struct-256 runs disagree on the chunk count: {sorted(n_chunks)}")
    meta = {"n_test": int(m[1]), "n_answer": int(m[2]), "n_docs": int(m[3].replace(",", "")),
            "n_chunks": n_chunks.pop()}
    ctx = json.loads((root / "results" / "m5" / "contexts.json").read_text(encoding="utf-8"))
    return {"paired": paired_tables(test_md), "summaries": summaries, "phase2": _phase2(phase2_md),
            "overlap": _overlap(test_md), "meta": meta,
            "contexts": {"seconds": ctx["generation"]["seconds"], "n": ctx["n"]}}


# ---------------------------------------------------------------- values


def find_row(res: dict, family: str, metric: str, candidate: str, reference: str) -> dict:
    rows = [r for r in res["paired"][(family, metric)] if (r["candidate"], r["reference"]) == (candidate, reference)]
    if len(rows) != 1:
        raise KeyError(f"{family}/{metric}: {candidate} vs {reference} matches {len(rows)} rows")
    return rows[0]


def primary(res: dict) -> list[tuple[str, dict]]:
    """The seven pre-registered claims: (family, row), on each family's first metric."""
    return [(fam, find_row(res, fam, FAMILIES[fam]["metrics"][0], display(a), display(b))) for fam, (a, b) in PRIMARY]


def _field(row: dict, field: str) -> str:
    return {"diff": signed, "ci": ci, "p_holm": pval, "p": pval, "label": LABEL_EN.get}[field](row[field])


def _meta(res: dict, name: str) -> str:
    p2 = res["phase2"]
    known = {**{k: f"{v:,}" for k, v in res["meta"].items()}, "agreement": f"{p2['agreement']:.1f}",
             "kappa": f"{p2['kappa']:.3f}", "n_labels": str(p2["n_labels"]), "n_phase2": str(p2["n_questions"]),
             "overlap_median": f"{res['overlap']['median']:.3f}",
             "ctx_hours": f"{res['contexts']['seconds'] / 3600:.1f}", "n_contexts": f"{res['contexts']['n']:,}"}
    words = ["no", "one", "two", "three", "four", "five", "six", "seven"]
    known["n_primary"] = words[len(PRIMARY)]
    known["n_primary_recommended"] = words[sum(r["label"] == "önerilir" for _, r in primary(res))]
    rows = p2["labels"]
    n = sum(int(r["n"]) for r in rows)
    for who in ("human", "judge"):  # overall correct rate of the hand-labelled answers, weighted by n
        known[f"labels_{who}_pct"] = f"{sum(float(r[f'{who}-correct %']) * int(r['n']) for r in rows) / n:.1f}"
    return known[name]


def resolve(res: dict, spec: tuple) -> str:
    kind, *args = spec
    if kind == "paired":
        *row_key, field = args
        return _field(find_row(res, *row_key), field)
    if kind == "run":
        rq, chunking, name, cat, field = args
        return f"{res['summaries'][(rq, chunking, name)][cat][field]:.2f}"
    if kind == "phase2":
        p, col = args
        return f"{float(res['phase2']['pipelines'][p][{'judge': 'judge', 'fact': 'judge FACT', 'interp': 'judge INTERP'}[col]]):.1f}"
    if kind == "phase2_paired":
        slug, cand, ref, field = args
        rows = [r for r in res["phase2"]["paired"][slug] if (r["candidate"], r["reference"]) == (cand, ref)]
        if len(rows) != 1:
            raise KeyError(f"Phase 2 {slug}: {cand} vs {ref} matches {len(rows)} rows")
        return _field(rows[0], field)
    if kind == "meta":
        return _meta(res, *args)
    raise ValueError(f"unknown value kind {kind!r}")


def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *("| " + " | ".join(r) + " |" for r in rows)])


def paired_md(rows: list[dict]) -> str:
    return _table(["Candidate", "Reference", "n", "wins", "losses", "Δ (points)", "95% CI", "p (Holm)", "Decision"],
                  [[short(r["candidate"]), short(r["reference"]), str(r["n"]), str(r["wins"]), str(r["losses"]),
                    signed(r["diff"]), ci(r["ci"]), pval(r["p_holm"]), LABEL_EN[r["label"]]] for r in rows])


def primary_md(res: dict) -> str:
    metric = {fam: FAMILIES[fam]["metrics"][0] for fam in FAMILIES}
    label = {"hit": "hit@512", "answer_in_context": "answer@512"}
    return _table(["Question", "Candidate", "Reference", "Metric", "Δ (points)", "95% CI", "p (Holm)", "Decision"],
                  [[PRIMARY_NAME[fam], short(r["candidate"]), short(r["reference"]), label[metric[fam]],
                    signed(r["diff"]), ci(r["ci"]), pval(r["p_holm"]), LABEL_EN[r["label"]]] for fam, r in primary(res)])


def runs_md(res: dict, rq: str) -> str:
    keys = [k for k in res["summaries"] if k[0] == rq]
    head = (["Chunking"] if rq == "rq1" else []) + ["Run", "hit@512", "answer@512", "hit FACTUAL",
                                                    "hit INTERPRETATION", "hit@1024"]
    rows = []
    for k in keys:
        s = res["summaries"][k]
        rows.append(([k[1]] if rq == "rq1" else []) + [short(k[2])] + [
            f"{v:.2f}" for v in (s["ALL"]["hit"], s["ALL"]["answer_in_context"], s["FACTUAL"]["hit"],
                                 s["INTERPRETATION"]["hit"], s["ALL"]["hit@1024"])])
    return _table(head, rows)


def phase2_md(res: dict) -> str:
    p = res["phase2"]["pipelines"]
    return _table(["Pipeline", "Definition", "judge accuracy", "FACTUAL", "INTERPRETATION", "contains answer (eligible)",
                   "answered \"not found\""],
                  [[k, short(r["Definition"]), *(resolve(res, ("phase2", k, c)) for c in ("judge", "fact", "interp")),
                    r["contains (eligible)"], r["not found"]] for k, r in p.items()])


def labels_md(res: dict) -> str:
    return _table(["Pipeline", "n", "human: correct %", "judge: correct %"],
                  [[r["Pipeline"], r["n"], r["human-correct %"], r["judge-correct %"]] for r in res["phase2"]["labels"]])


def overlap_md(res: dict) -> str:
    return _table(["Run", "RQ", "hit@512, low-overlap half", "hit@512, high-overlap half"],
                  [[short(r["run"]), r["rq"], f"{r['low']:.2f}", f"{r['high']:.2f}"] for r in res["overlap"]["rows"]])


def values(res: dict) -> dict[str, str]:
    """Every placeholder value of the report template: the tables and the SCALARS."""
    v = {"table.primary": primary_md(res), "table.phase2": phase2_md(res), "table.labels": labels_md(res),
         "table.overlap": overlap_md(res)}
    for (fam, metric), rows in res["paired"].items():
        v[f"table.paired.{fam}.{METRIC_SLUG[metric]}"] = paired_md(rows)
    for rq in RQ_DIRS:
        v[f"table.runs.{rq}"] = runs_md(res, rq)
    for slug, rows in res["phase2"]["paired"].items():
        v[f"table.phase2.{slug}"] = paired_md(rows)
    v.update({k: resolve(res, spec) for k, spec in SCALARS.items()})
    return v


# ---------------------------------------------------------------- figure data (PLAN-M6 T3)


def fig_primary(res: dict) -> list[tuple[str, float, tuple[float, float], str]]:
    """(question, Δ, 95% CI, decision) of the seven primary claims."""
    return [(PRIMARY_NAME[fam], r["diff"], r["ci"], LABEL_EN[r["label"]]) for fam, r in primary(res)]


def fig_primary_labels(res: dict) -> list[str]:
    """Row labels of the primary-claims figure: the question and its metric (RQ1 is answer@512, the rest hit@512)."""
    label = {"hit": "hit@512", "answer_in_context": "answer@512"}
    return [f"{PRIMARY_NAME[fam]}, {label[FAMILIES[fam]['metrics'][0]]}" for fam, _ in primary(res)]


def fig_rq1(res: dict) -> dict[str, list[tuple[str, float]]]:
    """answer@512 by chunking (the RAGTurk chunker first), per retriever."""
    return {ret: [(c, res["summaries"][("rq1", c, ret)]["ALL"]["answer_in_context"])
                  for c in ("ragturk", *RQ1_CANDIDATES)] for ret in ("bm25-raw", "bge-m3")}


def fig_pipelines(res: dict) -> list[tuple[str, float]]:
    """hit@512 from dense alone to the full pipelines: e5, e5 + reranker, then the RQ4 pipelines C0-C3, in that
    order, each labelled with its PLAN-M4 name."""
    hit = {k: s["ALL"]["hit"] for k, s in res["summaries"].items()}
    rows = [(short(n), hit[("rq5", S256, n)]) for n in (E5, config_name(E5, BGE_RR))]
    rq4 = [("C0", C0), ("C1", C1), ("C1-ctx", RERANK_CTX), ("C2", C2), ("C3", C3)]
    return rows + [(f"{c}: {short(n)}", hit[("rq4-pipeline", S256, n)]) for c, n in rq4]


def fig_phase2(res: dict) -> list[tuple[str, float, float]]:
    """(pipeline, judge accuracy on FACTUAL, on INTERPRETATION)."""
    return [(p, float(resolve(res, ("phase2", p, "fact"))), float(resolve(res, ("phase2", p, "interp"))))
            for p in res["phase2"]["pipelines"]]
