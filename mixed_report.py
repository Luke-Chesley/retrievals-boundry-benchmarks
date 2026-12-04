"""Verify previous controls and render results for the pair-mixture sweep."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from mixed_adapter import STATS


def verify_endpoints(directory, original_path):
    with gzip.open(original_path, "rt", newline="") as fp:
        original = {(r["dataset"], r["base"], r["query"], r["method"]): r for r in csv.DictReader(fp)}
    control = {("frozen", -1): "baseline", ("full", 0): "global_pairwise",
               ("full", 100): "boundary_gain", ("tail25", 100): "boundary_gain_fixed_pool_tail"}
    matches = 0
    with gzip.open(directory / "per_query.csv.gz", "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            if int(r["seed"]) not in (0, 1234):
                continue
            label = control.get((r["policy"], int(r["missed_pct"])))
            if not label:
                continue
            key = (r["dataset"], r["base"], r["query"], label)
            for metric in STATS:
                assert math.isclose(float(r[metric]), float(original[key][metric]), abs_tol=1e-8), (key, metric)
            matches += 1
    assert matches == sum(r["method"] == "baseline" for r in original.values()) * 4
    return matches


def pct(r, key):
    return float(r[key]) * 100


def fmt(r, key, versus):
    return (f"{pct(r, key + '_delta_' + versus):+.2f} "
            f"[{pct(r, key + '_lo_' + versus):+.2f}, {pct(r, key + '_hi_' + versus):+.2f}]")


def report(directory, matches):
    with (directory / "aggregate.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    m = json.loads((directory / "manifest.json").read_text())
    lines = ["# Ordinary and missed pair mixtures", "",
             "Same corpus, frozen encoders, train/test queries, query-adapter architecture,",
             "optimizer settings, and candidate budget as the first experiment. Ratios",
             "are explicitly reserved shares of boundary-mined pairs; unrestricted ordinary",
             "mining can already produce some crossing pairs. A chosen pair never appears",
             "twice in the same training run.", "",
             f"Reproduced **{matches:,}** frozen/original per-query control rows at the original seed.",
             "", "~~~sh",
             "OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python mixed_adapter.py --cache cache",
             "python mixed_report.py", "~~~", "",
             "Deltas are percentage points. First average each query across three training",
             "seeds, then paired-bootstrap queries for 95% intervals. These are exploratory",
             "comparisons on the same test sets, without multiple-test adjustment or",
             "independent confirmation of any best-looking ratio.", ""]
    for policy, title in (("full", "Full-corpus re-retrieval"), ("tail25", "Fixed pool, at most 25 tail swaps")):
        lines += [f"## {title}", "",
                  "| Dataset | Encoder | Explicit missed share | SetGain@500 | Δ vs. frozen [95% CI] | Δ vs. ordinary under same policy [95% CI] | Δ first-stage nDCG@10 vs. frozen |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in rows:
            if r["policy"] != policy:
                continue
            lines += [f"| {r['dataset']} | {r['base']} | {r['missed_pct']}% | "
                      f"{pct(r, 'set_gain500'):.2f}% | {fmt(r, 'set_gain500', 'frozen')} | "
                      f"{fmt(r, 'set_gain500', 'ordinary')} | {pct(r, 'ndcg10_delta_frozen'):+.2f} |"]
        lines += [""]
    lines += ["Tail swaps leave ranks 1–250 fixed, so first-stage nDCG@10 cannot change.",
              "The aggregate CSV also includes the frozen MiniLM downstream probe,",
              "Recall@500, nDCG@500, and the per-seed contrasts.", "",
              "## Matched pair budgets", "",
              "| Dataset / encoder | Pairs per arm by seed | Realized crossing share at 0% / 10% / 25% / 50% / 100% (seed mean) |",
              "|---|---|---|"]
    for k, cfg in m["datasets"].items():
        runs = list(cfg["runs"].values())
        counts = ", ".join(str(r["mining"]["pairs_per_arm"]) for r in runs)
        share = " / ".join(
            f"{sum(r['ratios'][str(f)]['realized_cross_boundary_pairs']/r['ratios'][str(f)]['total_pairs'] for r in runs) / len(runs):.1%}"
            for f in m["ratios"])
        lines.append(f"| {k} | {counts} | {share} |")
    lines += ["", "[Aggregate metrics](aggregate.csv) · [Per-query results](per_query.csv.gz) · [Run manifest](manifest.json)", ""]
    (directory / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?", default=Path("results/mixed"))
    p.add_argument("--original", type=Path, default=Path("results/adapter_per_query.csv.gz"))
    a = p.parse_args()
    count = verify_endpoints(a.directory, a.original)
    print(f"Reproduced {count:,} original per-query controls.")
    report(a.directory, count)
