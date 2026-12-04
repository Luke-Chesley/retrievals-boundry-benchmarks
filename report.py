"""Generate a compact Markdown results report and a self-contained SVG plot."""
import argparse
import csv
import gzip
import html
import json
from pathlib import Path

import numpy as np

from benchmark import bootstrap


def pct(x):
    return f"{100 * float(x):.2f}%"


def delta(x):
    return f"{100 * float(x):+.2f} pp"


def line_ci(row, key):
    return f"{delta(row['delta_' + key])} [{delta(row['ci_low_' + key])}, {delta(row['ci_high_' + key])}]"


def render(out):
    with (out / "aggregate.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    with gzip.open(out / "per_query.csv.gz", "rt", newline="") as fp:
        main = {(r["dataset"], r["base"], r["query"], r["method"]): r
                for r in csv.DictReader(fp)
                if r["budget"] == "25"}
    manifest = json.loads((out / "manifest.json").read_text())
    data = list(manifest["datasets"])
    lines = ["# Measured results", "",
             "These are held-out, macro-averaged query metrics. Deltas and 95% paired query-bootstrap",
             "intervals are relative to the same first-stage retriever. The 25-swap cap is the",
             "main comparison; 10 and 50 are sensitivity checks, not selected on test.",
             "", "## First-stage retrieval baselines", "",
             "| Dataset | Retriever | nDCG@10 | nDCG@500 | Recall@500 | SetGain@500 | Pool recall@2,000 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["method"] == "baseline":
            lines.append("| " + " | ".join([r["dataset"], r["base"]] + [
                pct(r[k]) for k in ("ndcg10", "ndcg500", "recall500", "set_gain500", "pool_recall2000")]) + " |")
    lines += ["", "## Top-500 intervention: 25-swap cap", "",
              "| Dataset | Base | Method | Mean swaps | Δ Recall@500 [95% CI] | Δ SetGain@500 [95% CI] | Δ downstream nDCG@10 [95% CI] |",
              "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        if r["budget"] not in ("25", "-1"):
            continue
        lines.append("| " + " | ".join([r["dataset"], r["base"], r["method"],
                     f"{float(r['swaps']):.1f}" if r["swaps"] else "—",
                     *[line_ci(r, k) for k in ("recall500", "set_gain500", "downstream_ndcg10")]]) + " |")
    lines += ["", "Full rerank is not swap-capped or head-protected. The label oracle is not deployable;",
              "it uses the held-out qrels and is only a headroom diagnostic.", "",
              "## Does boundary-aware training beat ordinary pairwise training?", "",
              "Same retriever, swap policy and cap (25); difference in SetGain@500 on identical queries.", "",
              "| Dataset | Base | Contrast | Difference [paired 95% CI] |",
              "|---|---|---|---:|"]
    for dataset in data:
        for base in ("bm25", "bge"):
            for lhs, rhs in (("boundary_gain", "global_pairwise"),
                             ("boundary_gain", "boundary_uniform"),
                             ("boundary_gain_tail", "boundary_gain")):
                d = np.asarray([float(r["set_gain500"]) -
                                float(main[(ds, bb, q, rhs)]["set_gain500"])
                                for (ds, bb, q, m), r in main.items()
                                if (ds, bb, m) == (dataset, base, lhs)])
                lo, hi = bootstrap(d, manifest["config"]["seed"])
                lines.append(f"| {dataset} | {base} | {lhs} vs. {rhs} | {delta(d.mean())} [{delta(lo)}, {delta(hi)}] |")
    lines += ["", "The tail-only contrast changes the allowed eviction slots, not the model.",
              "", "![SetGain delta by swap cap](swap-budget.svg)", "",
              "## How to read this", "",
              "- The protected first 10 are unchanged by construction, so their first-stage nDCG@10",
              "  cannot independently validate the swap. Downstream nDCG@10 instead scores each new",
              "  candidate set with the same frozen MiniLM scorer.",
              "- Pairwise confidence intervals resample queries, not documents. They are descriptive",
              "  and are not adjusted for multiple comparisons.",
              "- Inspect promotion/eviction counts and unjudged fractions in the aggregate CSV before",
              "  treating a measured difference as a change in real relevance.",
              "", "See [aggregate.csv](aggregate.csv) for all caps,",
              "[manifest.json](manifest.json) for run settings, and",
              "[per_query.csv.gz](per_query.csv.gz) for per-query metrics.", ""]
    lines += ["## Diagnostic: the base-score shortcut", "",
              "A boundary-mined positive always has a worse original base rank than its paired",
              "negative. If the scorer also sees that base rank, it can fit the sampling rule",
              "rather than relevance. The coefficients on the base features help diagnose this;",
              "the rank feature increases for better original ranks.", "",
              "| Dataset | Base | Global score coefficient | Boundary-gain score coefficient | Global rank coefficient | Boundary-gain rank coefficient |",
              "|---|---|---:|---:|---:|---:|"]
    for ds in data:
        for base, i in (("bm25", 0), ("bge", 2)):
            glob = manifest["datasets"][ds]["models"][base + "/global_pairwise"]["weights"]
            bound = manifest["datasets"][ds]["models"][base + "/boundary_gain"]["weights"]
            lines.append(f"| {ds} | {base} | {glob[i]:+.3f} | {bound[i]:+.3f} | {glob[i+1]:+.3f} | {bound[i+1]:+.3f} |")
    lines += ["", "This is a feature-design failure mode, not evidence that missed pairs can never help.",
              "The separate query-adapter experiment does not see the original rank as an input.", "",
              "[See the full-corpus retriever training comparison](ADAPTER_RESULTS.md).", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))
    points = [r for r in rows if r["method"] in ("global_pairwise", "boundary_uniform", "boundary_gain", "boundary_gain_tail")]
    max_abs = max(.01, max(abs(float(r["delta_set_gain500"])) for r in points)) * 1.16
    colors = {"global_pairwise": "#4263a9", "boundary_uniform": "#b4662e", "boundary_gain": "#147d6f", "boundary_gain_tail": "#7c3a96"}
    width, height = 800, 78 + 192 * len(data)
    def text(x, y, value, size=13, fill="#243447", anchor="start"):
        return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{html.escape(value)}</text>'
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="SetGain change by swap cap">',
             '<rect width="100%" height="100%" fill="#f8fafc"/>',
             '<g font-family="system-ui,sans-serif">',
             text(26, 28, "Candidate-set quality by swap cap", 21),
             text(26, 49, "Δ SetGain@500 vs. the same first-stage retriever (percentage points)", 13),
             text(26, height - 12, "Blue: global pairwise   |   Amber: boundary uniform   |   Green: boundary gain   |   Purple: tail-only")]
    for a, ds in enumerate(data):
        for b, base in enumerate(("bm25", "bge")):
            x0, y0 = 76 + b * 390, 72 + a * 192
            parts.append(text(x0, y0 + 16, f"{ds} · {base.upper()}", 15))
            for yval in (-1, 0, 1):
                y = y0 + 81 - yval * 45
                parts.extend([f'<path d="M{x0} {y}h270" stroke="{("#637083" if yval == 0 else "#d6dce5")}" fill="none"/>',
                              text(x0 - 8, y + 4, f"{100 * max_abs * yval:+.1f}", 10, anchor="end")])
            for c, cap in enumerate((10, 25, 50)):
                parts.append(text(x0 + 30 + c * 105, y0 + 147, str(cap), 12, anchor="middle"))
            for method, color in colors.items():
                rs = sorted((r for r in points if (r["dataset"], r["base"], r["method"]) ==
                             (ds, base, method)), key=lambda r: int(r["budget"]))
                xy = [(x0 + 30 + j * 105, y0 + 81 - 45 * float(r["delta_set_gain500"]) / max_abs)
                      for j, r in enumerate(rs)]
                coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
                parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.3"/>')
                for x, y in xy:
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>')
    parts.append("</g></svg>")
    (out / "swap-budget.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    render(p.parse_args().directory)
