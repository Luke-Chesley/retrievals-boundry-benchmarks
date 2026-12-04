"""Test whether one-coordinate solutions depend on the embedding basis.

This is a diagnostic on score factors, not a physical ONNX weight edit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import K, edits, make_target, rank, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def variant(raw, d, guard, hold, i, item):
    score = unit(raw) @ d.T
    base = top500(score)
    proposed = sorted(edits(raw[i], d, item), key=lambda x: (abs(x[1]), x[0]))
    if not proposed:
        return {"feasible_signed_directions": 0}
    rows = []
    for j, dx in proposed[:24]:
        q = raw[guard].copy()
        q[:, j] += dx
        got = top500(unit(q) @ d.T)
        swaps = sum(K - len(set(a) & set(b)) for a, b in zip(base[guard], got))
        top10 = int(np.any(base[guard, :10] != got[:, :10], axis=1).sum())
        rows.append((swaps, top10, abs(dx), j, dx))
    guard_swaps, _, _, j, dx = min(rows)
    q = raw.copy()
    q[:, j] += dx
    new = unit(q) @ d.T
    got = top500(new[hold])
    return {"feasible_signed_directions": len(proposed), "guard_screened": len(rows),
            "chosen_coordinate": j, "offset": dx, "symbolic_target_after": rank(new[i], item),
            "guard_total_candidate_swaps": guard_swaps,
            "heldout_sets_changed": sum(set(x) != set(y) for x, y in zip(base[hold], got))}


def run(o):
    q, docs, _, rel, _, _ = data(o.cache)
    q0, d = wands_embeddings(o.cache, q, docs, o.threads)
    design = sorted((i for i, t in enumerate(q) if not held_out(t)),
                    key=lambda i: hashlib.sha256(("single-beta-guard:" + normalized_query(q[i])).encode()).digest())
    guard = np.asarray(design[:32])
    hold = np.array([i for i, s in enumerate(q) if held_out(s)])
    t = make_target(q0, d, design[32:], rel, 501, 520, set())
    if not t:
        raise ValueError("No baseline miss")
    before, i, item = t
    ref = q0 @ d.T
    target = {"baseline_rank": before, "dimensions": q0.shape[1], "guard_queries": len(guard),
              "heldout_queries": len(hold), "scope": "Symbolic post-embedding coordinate offsets; no model weights changed.",
              "bases": {}}
    rng = np.random.default_rng(379)
    basis = [("original", np.eye(q0.shape[1], dtype=np.float32))]
    for s in range(o.bases):
        Q, R = np.linalg.qr(rng.standard_normal((q0.shape[1], q0.shape[1])))
        basis.append((f"orthogonal_{s + 1}", (Q * np.sign(np.diag(R))).astype(np.float32)))
    for name, m in basis:
        a, b = q0 @ m, d @ m
        sol = variant(a, b, guard, hold, i, item)
        sol["max_unedited_score_delta"] = float(np.max(np.abs(unit(a) @ b.T - ref)))
        sol["unedited_target_rank"] = rank(unit(a[i][None, :])[0] @ b.T, item)
        target["bases"][name] = sol
        print(name, json.dumps(sol), flush=True)
    o.out.write_text(json.dumps(target, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/basis-dependence.json"))
    p.add_argument("--bases", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
