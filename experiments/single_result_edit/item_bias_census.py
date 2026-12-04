"""Census rank-local exact-item admissions using one explicit indexed item bias."""
import argparse
import json
from pathlib import Path

import numpy as np

from quantized_event_map import score_counts
from run import rank, stable_top, top500
from wands_transfer import data, held_out, wands_embeddings


def minima(x):
    first = np.argmin(x, axis=0)
    k = np.arange(x.shape[1])
    a = x[first, k].copy()
    x[first, k] = np.inf
    b = x.min(axis=0)
    x[first, k] = a
    return first, a, b


def other_minimum(params, i, j):
    first, a, b = params
    return float(b[j] if first[j] == i else a[j])


def run(o):
    queries, docs, _, rel, _, _ = data(o.cache)
    q, d = wands_embeddings(o.cache, queries, docs, o.threads)
    scores = q @ d.T
    ranking = np.array([stable_top(s, o.hi) for s in scores])
    cut = scores[np.arange(len(q)), ranking[:, 499]]
    base = ranking[:, :500]
    gaps = cut[:, None] - scores
    np.maximum(gaps, np.float32(0), out=gaps)
    rr = np.arange(len(q))[:, None]
    gaps[rr, base] = np.inf
    guard_idx = np.array([i for i, s in enumerate(queries) if not held_out(s)])
    test_idx = np.array([i for i, s in enumerate(queries) if held_out(s)])
    test_set = set(test_idx)
    closed_mem = minima(gaps)
    fit_mem = minima(gaps[guard_idx])
    gaps[rr, base[:, 1:]] = scores[rr, base[:, :-1]] - scores[rr, base[:, 1:]]
    closed_rank = minima(gaps)
    fit_rank = minima(gaps[guard_idx])
    guard_remap = {i: k for k, i in enumerate(guard_idx)}
    bands = [(501, 520), (521, 600), (601, o.hi)]
    out = {"features": "One explicit global positive score bias for one item; not an existing encoder weight.",
           "datasets": {"queries": len(q), "docs": len(d)}, "safe_margin": o.eps, "bands": [], "physical": []}

    fit_chosen = []
    for lo, hi in bands:
        summary = {"original_ranks": [lo, hi], "eligible_pairs": 0, "closed_membership_eligible": 0,
                   "closed_top500_order_eligible": 0, "ordered_cases_evicted": {"Exact": 0, "Partial": 0, "Irrelevant": 0, "Unjudged": 0},
                   "design_pairs": 0, "design_membership_eligible": 0,
                   "design_top500_order_eligible": 0, "design_membership_eligible_without_full_cohort_margin": 0,
                   "design_top500_order_eligible_without_full_cohort_margin": 0}
        replay = None
        blind_cases = []
        for i in range(len(q)):
            for rank0, j in enumerate(ranking[i, lo - 1:hi], lo):
                if rel[i].get(int(j)) != 3:
                    continue
                # A buffered minimum; stable spillover classification is conservative
                # around tied or sub-epsilon thresholds.
                delta = float(cut[i]) - float(scores[i, j]) + o.eps
                cm = delta + o.eps < other_minimum(closed_mem, i, j)
                cr = delta + o.eps < other_minimum(closed_rank, i, j)
                summary["eligible_pairs"] += 1
                summary["closed_membership_eligible"] += cm
                summary["closed_top500_order_eligible"] += cr
                if cr:
                    label = {3: "Exact", 2: "Partial", 0: "Irrelevant"}.get(rel[i].get(int(base[i, -1])), "Unjudged")
                    summary["ordered_cases_evicted"][label] += 1
                    if replay is None:
                        replay = (rank0, i, int(j), delta, lo)
                if i in test_set:
                    continue
                summary["design_pairs"] += 1
                gm = delta + o.eps < other_minimum(fit_mem, guard_remap[i], j)
                gr = delta + o.eps < other_minimum(fit_rank, guard_remap[i], j)
                summary["design_membership_eligible"] += gm
                summary["design_top500_order_eligible"] += gr
                # Fit ranking uses only design metrics; the false rate is audited
                # afterward against all protected WANDS queries.
                summary["design_membership_eligible_without_full_cohort_margin"] += gm and not cm
                summary["design_top500_order_eligible_without_full_cohort_margin"] += gr and not cr
                if gr:
                    blind_cases.append((delta, rank0, i, int(j)))
        out["bands"].append(summary)
        if replay is not None:
            rank0, i, j, delta, domain = replay
            patched = scores.copy()
            patched[:, j] += np.float32(delta)
            r = top500(patched)
            outside = np.arange(len(q)) != i
            out["physical"].append({"fit_type": "whole_cohort_order", "band_start": domain, "rank_before": rank0,
                                    "rank_after": rank(patched[i], j), "changed_other_score_rows": int(np.count_nonzero(patched[outside, j] != scores[outside, j])),
                                    "other_sorted_lists_identical": int(np.all(r[outside] == base[outside], axis=1).sum()),
                                    "target_judgment_moves": score_counts(base[i], r[i], rel[i])})
        if blind_cases:
            fit_chosen.append(min(blind_cases))
    out["heldout_examples"] = []
    for delta, rank0, i, j in fit_chosen:
        patched = scores.copy()
        patched[:, j] += np.float32(delta)
        r = top500(patched)
        out["heldout_examples"].append({"rank_before": rank0, "rank_after": rank(patched[i], j),
                                        "held_out_queries": len(test_idx),
                                        "held_out_orders_changed": int(np.any(r[test_idx] != base[test_idx], axis=1).sum()),
                                        "held_out_memberships_changed": sum(set(x) != set(y) for x, y in zip(r[test_idx], base[test_idx]))})
    for row in out["bands"]:
        print(json.dumps(row), flush=True)
    temp = o.out.with_suffix(".partial.json")
    temp.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
    temp.replace(o.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/item-bias-census.json"))
    p.add_argument("--hi", type=int, default=2000)
    p.add_argument("--eps", type=float, default=4e-7)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
