"""Measure whether one explicit item offset can remove one wrong retrieval result."""
import argparse
import json
from pathlib import Path

import numpy as np

from item_bias_census import minima, other_minimum
from quantized_event_map import score_counts
from run import rank, stable_top, top500
from wands_transfer import data, held_out, wands_embeddings


def run(o):
    queries, docs, _, relevance, _, _ = data(o.cache)
    q, d = wands_embeddings(o.cache, queries, docs, o.threads)
    scores = q @ d.T
    rows = np.arange(len(q))[:, None]
    ranking = np.array([stable_top(s, 501) for s in scores])
    base = ranking[:, :500]
    replacement = ranking[:, 500]
    baseline_scores = scores[rows, ranking]
    hold = np.array([held_out(x) for x in queries])
    fit = np.flatnonzero(~hold)
    fit_index = {i: k for k, i in enumerate(fit)}
    # A negative bias cannot add an item to a different query; it can only
    # disturb queries that already have that item inside their original list.
    guard_gap = np.full(scores.shape, np.inf, dtype=np.float32)
    guard_gap[rows, base] = baseline_scores[:, :500] - baseline_scores[:, 500:]
    all_mem = minima(guard_gap)
    fit_mem = minima(guard_gap[fit])
    guard_gap[rows, base] = baseline_scores[:, :500] - baseline_scores[:, 1:]
    all_order = minima(guard_gap)
    fit_order = minima(guard_gap[fit])
    result = {"queries": len(q), "items": len(d), "guard_epsilon": o.margin,
              "scope": "One negative explicit score bias on the indexed item, not a learned E5 weight.",
              "bands": [], "physical": []}
    grades = {3: "Exact", 2: "Partial", 0: "Irrelevant"}
    for lo, hi in [(1, 10), (11, 250), (251, 480), (481, 500)]:
        bucket = {"before_rank": [lo, hi], "judged_irrelevant_in_candidates": 0,
                  "other_memberships_protected": 0, "other_ordered_lists_protected": 0,
                  "ordered_list_replacement_grades": {k: 0 for k in (*grades.values(), "Unjudged")},
                  "fit_ordered_list_eligible": 0, "fit_edits_without_full_guard_margin": 0}
        eligible = []
        for i, items in enumerate(base):
            for p, j in enumerate(items[lo - 1:hi], lo - 1):
                if relevance[i].get(j) != 0:
                    continue
                bucket["judged_irrelevant_in_candidates"] += 1
                delta = float(baseline_scores[i, p]) - float(baseline_scores[i, 500]) + o.margin
                kept_mem = delta + o.margin < other_minimum(all_mem, i, j)
                kept_order = delta + o.margin < other_minimum(all_order, i, j)
                bucket["other_memberships_protected"] += kept_mem
                bucket["other_ordered_lists_protected"] += kept_order
                if kept_order:
                    grade = grades.get(relevance[i].get(replacement[i]), "Unjudged")
                    bucket["ordered_list_replacement_grades"][grade] += 1
                    if grade == "Exact":
                        eligible.append((delta, p + 1, i, j))
                if i in fit_index and delta + o.margin < other_minimum(fit_order, fit_index[i], j):
                    bucket["fit_ordered_list_eligible"] += 1
                    bucket["fit_edits_without_full_guard_margin"] += not kept_order
        result["bands"].append(bucket)
        print(json.dumps(bucket), flush=True)
        if eligible:
            delta, before, i, j = min(eligible)
            patch = scores.copy()
            patch[:, j] -= np.float32(delta)
            after = top500(patch)
            keep = np.arange(len(q)) != i
            result["physical"].append({"demoted_item_rank_before": before, "demoted_item_rank_after": rank(patch[i], j),
                                       "unrelated_top500_ordered_lists_unchanged": int(np.all(after[keep] == base[keep], axis=1).sum()),
                                       "unrelated_score_rows_changed": int(np.count_nonzero(scores[keep, j] != patch[keep, j])),
                                       "target_moves": score_counts(base[i], after[i], relevance[i])})
    temp = o.out.with_suffix(".partial.json")
    temp.write_text(json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n")
    temp.replace(o.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/item-demotion-census.json"))
    p.add_argument("--margin", type=float, default=4e-7)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
