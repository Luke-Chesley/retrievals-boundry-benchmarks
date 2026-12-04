"""Render the actual retriever-training experiment as Markdown."""
import argparse
import csv
import json
from pathlib import Path

from report import delta, line_ci, pct


def render(path):
    manifest = json.loads((path / "adapter_manifest.json").read_text())
    with (path / "adapter_aggregate.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    lines = [
        "# The trained retriever: from missed pairs to new retrieval",
        "",
        "Unlike the fixed-pool experiment, **full retrieval** scores every corpus document again.",
        "Only a query-side adapter for BGE or E5 is trained. This is not transformer fine-tuning.",
        "The full-retrieval arms may change the first ten results and are not swap-capped.",
        "",
        "## Full-corpus results",
        "",
        "| Dataset | Base | Method | nDCG@10 | Pool recall@2,000 | Recall@500 | Δ SetGain@500 vs. frozen base [95% CI] | Δ SetGain@500 vs. global adapter [95% CI] | New top-500 docs/query from outside original 2,000 | Judged relevant recovered from outside original 2,000 (total) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        group = ("fixed-pool, tail-only" if r["method"] == "boundary_gain_fixed_pool_tail" else r["method"])
        comp = "—"
        if r["method"] in ("boundary_gain", "boundary_uniform"):
            comp = (f"{delta(r['delta_vs_global_set_gain500'])} "
                    f"[{delta(r['ci_low_vs_global_set_gain500'])}, {delta(r['ci_high_vs_global_set_gain500'])}]")
        lines.append("| " + " | ".join([r["dataset"], r["base"], group, pct(r["ndcg10"]),
                     pct(r["pool_recall2000"]), pct(r["recall500"]), line_ci(r, "set_gain500"),
                     comp, f"{float(r['mean_outside_old_2000']):.1f}", r["total_relevant_from_outside_old_2000"]]) + " |")
    lines += ["", "The fixed-pool row is a bridge to the swap experiment: it keeps ranks 1–250",
              "and permits at most 25 displacements from 251–500 using the trained adapter.",
              "Its first-stage nDCG@10 is unchanged by construction. Full details, including",
              "downstream MiniLM nDCG@10 and per-query scores, are in the result files.", "",
              "## Training coverage", "",
              "| Dataset / Base | Train queries | Test queries | Matched pairs per arm | Boundary train queries represented | Non-unit weights in graded arm |",
              "|---|---:|---:|---:|---:|---:|"]
    for k, v in manifest["datasets"].items():
        lines.append(f"| {k} | {v['train_queries']:,} | {v['test_queries']:,} | {v['pairs_per_arm']:,} | {v['boundary_queries']:,} | {v['graded_gap_pairs']:,} |")
    lines += ["", "[Aggregate CSV](adapter_aggregate.csv) · [Per-query metrics](adapter_per_query.csv.gz) · [Training manifest](adapter_manifest.json)", ""]
    (path / "ADAPTER_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    render(p.parse_args().directory)
