"""Can two item-index biases make a specific Exact-for-Irrelevant swap locally?"""
import argparse
import json
from pathlib import Path

import numpy as np

from item_bias_census import minima, other_minimum
from quantized_event_map import score_counts
from run import rank, stable_top, top500
from wands_transfer import data, wands_embeddings


def run(o):
    queries, docs, _, relevance, _, _ = data(o.cache)
    q, d = wands_embeddings(o.cache, queries, docs, o.threads)
    scores = q @ d.T
    rr = np.arange(len(q))[:, None]
    ranking = np.array([stable_top(s, 520) for s in scores])
    base = ranking[:, :500]
    sorted_scores = scores[rr, ranking]
    membership = np.zeros(scores.shape, dtype=bool)
    membership[rr, base] = True

    ups = np.maximum(sorted_scores[:, 499, None] - scores, 0.)
    ups[rr, base[:, :1]] = np.inf
    ups[rr, base[:, 1:]] = sorted_scores[:, :499] - sorted_scores[:, 1:500]
    up_cap = minima(ups)
    del ups
    downs = np.full(scores.shape, np.inf, dtype=np.float32)
    downs[rr, base] = sorted_scores[:, :500] - sorted_scores[:, 1:501]
    down_cap = minima(downs)
    del downs

    loops, fit_query = 0, set()
    realizable = []
    eps = o.margin
    for i, r in enumerate(ranking):
        exact = [(k, j) for k, j in enumerate(r[501:], 502) if relevance[i].get(j) == 3]
        wrong = [(k, j) for k, j in enumerate(r[480:499], 481) if relevance[i].get(j) == 0]
        for ep, e in exact:
            xlow = float(sorted_scores[i, 500]) - float(scores[i, e]) + eps
            xcap = other_minimum(up_cap, i, e) - eps
            for wp, w in wrong:
                loops += 1
                ylow = float(scores[i, w]) - float(sorted_scores[i, 499]) + eps
                ycap = other_minimum(down_cap, i, w) - eps
                if xlow > xcap or ylow > ycap:
                    continue
                need = max(xlow + ylow, float(scores[i, w]) - float(scores[i, e]) + eps)
                gap = scores[:, w] - scores[:, e]
                keep = membership[:, w] & (gap >= 0)
                keep[i] = False
                joint_cap = float(np.min(gap[keep])) - eps if np.any(keep) else np.inf
                if need > min(xcap + ycap, joint_cap):
                    continue
                x = max(xlow, need - ycap)
                y = max(ylow, need - x)
                if x > xcap or y > ycap or x + y > joint_cap:
                    continue
                realizable.append((x + y, ep, wp, i, e, w, x, y))
                fit_query.add(i)

    replays = []
    for _, ep, wp, i, e, w, x, y in sorted(realizable)[:o.replays]:
        scored = scores.copy()
        scored[:, e] += np.float32(x)
        scored[:, w] -= np.float32(y)
        after = top500(scored)
        others = np.arange(len(q)) != i
        actual_in, actual_out = set(after[i]) - set(base[i]), set(base[i]) - set(after[i])
        replays.append({"exact_rank_before": ep, "exact_rank_after": rank(scored[i], e),
                        "irrelevant_rank_before": wp, "irrelevant_rank_after": rank(scored[i], w),
                        "all_other_ordered_lists_unchanged": int(np.all(after[others] == base[others], axis=1).sum()),
                        "same_only_candidate_swap": actual_in == {e} and actual_out == {w},
                        "target_moves": score_counts(base[i], after[i], relevance[i])})
    result = {"scope": "WANDS; explicit global item-index score offsets, not encoder weights.",
              "other_protected_query_count": len(q) - 1,
              "eligible_exact_vs_irrelevant_swaps": loops, "closed_cohort_conservative_feasible": len(realizable),
              "target_queries_with_a_feasible_swap": len(fit_query), "physical_replays": replays}
    print(json.dumps(result), flush=True)
    o.out.write_text(json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/paired-item-bias.json"))
    p.add_argument("--margin", type=float, default=1e-6)
    p.add_argument("--replays", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
