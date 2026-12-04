"""Audit an exact-score lower bound that applies even if both towers change."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from quantized_index import scalar_quantize
from run import make_target, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def augmented_r(gram, row):
    """R for [factor, one_hot(target)], obtained without copying the tall factor."""
    m = len(row)
    g = np.empty((m + 1, m + 1))
    g[:m, :m] = gram
    g[-1, :m] = g[:m, -1] = row
    g[-1, -1] = 1.
    return np.linalg.cholesky(g).T


def spectrum(q, d, i, j, gram_q, gram_d, deltas):
    # If Q_plus = U Rq and D_plus = V Rd, adding one isolated
    # score delta is U [Rq diag(1,...,1,delta) Rd^T] V^T.
    rq, rd = augmented_r(gram_q, q[i]), augmented_r(gram_d, d[j])
    out = {}
    for delta in deltas:
        z = np.ones(rq.shape[1])
        z[-1] = delta
        s = np.linalg.svd((rq * z) @ rd.T, compute_uv=False)
        tol = s[0] * 1e-12
        out[str(delta)] = {"numerical_rank_relative_tol_1e-12": int(np.sum(s > tol)),
                           "first_singular_value": float(s[0]),
                           "last_singular_value": float(s[-1])}
    return out


def run(o):
    Q, D, _, rel, _, _ = data(o.cache)
    q, d = wands_embeddings(o.cache, Q, D, o.threads)
    order = sorted((i for i, s in enumerate(Q) if not held_out(s)),
                   key=lambda i: hashlib.sha256(("single-beta-guard:" + normalized_query(Q[i])).encode()).digest())[32:]
    seen = set()
    targets = []
    for lo, hi in [(501, 520), (555, 590), (700, 850)]:
        t = make_target(q, d, order, rel, lo, hi, seen)
        if t:
            targets.append(t)
            seen.add(t[1])
    output = {"score_model": "Real-valued dot of cached or row-int8-dequantized normalized 384-d vectors, not the rounded BLAS score matrix.",
              "queries": len(q), "items": len(d), "dimensions": q.shape[1], "audits": {}}
    for label, qa, da in [("floating_factors", q, d), ("row_int8_factors", scalar_quantize(q), scalar_quantize(d))]:
        q64, d64 = unit(qa.astype(float)), unit(da.astype(float))
        gq, gd = q64.T @ q64, d64.T @ d64
        output["audits"][label] = [{"float_baseline_rank": r,
                                   "isolated_score_update": spectrum(q64, d64, i, j, gq, gd, [0., 1e-5, 1e-4, 1e-3])}
                                  for r, i, j in targets]
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"{len(targets)} pairs x 2 score models", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/rank-completion.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
