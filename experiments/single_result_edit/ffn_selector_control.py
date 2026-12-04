"""Compare candidate selectors at the same single-FFN-weight search budget."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ffn_weight import capture, closest_edit, one_weight, predict
from ffn_guard_margin import select as guard_margin_shortlist
from run import drift, make_target, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer

    q, docs, _, judgment, _, _ = data(o.cache)
    _, d = wands_embeddings(o.cache, q, docs, o.threads)
    cfg = json.loads(Path("models.json").read_text())["e5"]
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    A, R, _, g, b, eps = capture(ckpt, tk, cfg, q, o.threads)
    raw = raw_vectors(str(ckpt), tk, cfg, q, o.threads)
    base = unit(raw) @ d.T
    old = top500(base)
    test = np.array([i for i, t in enumerate(q) if held_out(t)])
    design = sorted((i for i, t in enumerate(q) if not held_out(t)),
                    key=lambda i: hashlib.sha256(("single-beta-guard:" + normalized_query(q[i])).encode()).digest())
    guard, available = np.array(design[:32]), design[32:]
    aset = np.mean(np.stack([np.abs(A[j]).mean(0) for j in guard]), axis=0)
    chosen, seen = [], set()
    for lo, hi in [(501, 520), (555, 590)]:
        t = make_target(unit(raw), d, available, judgment, lo, hi, seen)
        if t:
            chosen.append(t)
            seen.add(t[1])
    out = {"candidates_per_selector": o.budget, "guard_queries": len(guard), "heldout_queries": len(test), "targets": []}
    rng = np.random.default_rng(3154)
    for before, i, item in chosen:
        tail = int(old[i, -1])
        v = (d[item] - d[tail]) * g
        centered = R[i] - R[i].mean(1, keepdims=True)
        norm = np.sqrt((centered**2).mean(1, keepdims=True) + eps)
        t = centered / norm
        deriv = A[i].T @ ((v - v.mean() - t * (t * v).mean(1, keepdims=True)) / norm) / len(A[i])
        margin = float(-(d[item] - d[tail]) @ raw[i])
        guess = np.divide(margin, deriv, out=np.full_like(deriv, np.inf), where=np.abs(deriv) > 1e-7)
        mag = np.abs(guess)
        a = np.abs(A[i]).mean(0)
        logits = np.abs(v)
        # Only rule for proposing the coordinate differs; every rule then
        # uses the same derivative sign, nonlinear edit solver and safety checks.
        order = {
            "margin_sensitivity": np.argsort(mag.ravel(), kind="stable")[:o.budget],
            "margin_sensitivity_times_guard_activation": np.argsort((mag * (.02 + aset[:, None])).ravel(), kind="stable")[:o.budget],
            "activation_contrast_without_normalization_derivative": np.argsort(-((a / (.02 + aset))[:, None] * logits).ravel(), kind="stable")[:o.budget],
            "static_output_channel_only": np.argsort(-np.resize(logits, mag.size), kind="stable")[:o.budget],
            "random_from_local_step_in_bound": rng.choice(np.flatnonzero(mag.ravel() <= o.cap), size=o.budget, replace=False),
        }
        if o.rank_margin_guard_only:
            order = {"actual_guard_cutoff_margin_derivative": guard_margin_shortlist(
                guess, guard, base, d, raw, A, R, g, eps, o.cap, o.budget)}
        results, candidates, replays = {}, {}, {}
        for method, subset in order.items():
            fits = []
            for c in subset:
                c = int(c)
                if c not in candidates:
                    j, k = np.unravel_index(c, mag.shape)
                    dx = closest_edit(A, R, d, i, item, (j, k), guess[j, k], g, b, eps, o.cap) if np.isfinite(guess[j, k]) else None
                    if dx is None:
                        candidates[c] = None
                    else:
                        ng = np.stack([predict(A, R, gi, j, k, dx, g, b, eps) for gi in guard])
                        ng = top500(unit(ng) @ d.T)
                        swaps = sum(500 - len(set(a) & set(b)) for a, b in zip(old[guard], ng))
                        top10 = int(np.any(old[guard, :10] != ng[:, :10], axis=1).sum())
                        candidates[c] = (swaps, top10, abs(dx), c, dx)
                if candidates[c] is not None:
                    fits.append(candidates[c])
            res = {"feasible_nonlinear_candidates": len(fits)}
            if fits:
                risk, top, _, c, dx = min(fits)
                if c not in replays:
                    j, k = np.unravel_index(c, mag.shape)
                    net = onnx.load(str(ckpt))
                    name, dv = one_weight(net, j, k, dx)
                    new = unit(raw_vectors(net.SerializeToString(), tk, cfg, q, o.threads)) @ d.T
                    new_ranks = top500(new)
                    replays[c] = {"tensor": name, "coordinate": [int(j), int(k)], "stored_delta": dv, "target_after": rank(new[i], item),
                                  "predicted_guard_total_swaps": risk, "predicted_guard_changed_top10": top,
                                  "heldout": drift(base, new, old, new_ranks, test)}
                res["selected"] = replays[c]
            results[method] = res
            print(before, method, len(fits), res.get("selected", {}).get("target_after"), flush=True)
        out["targets"].append({"before": before, "selectors": results})
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/ffn-selector-control.json"))
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--cap", type=float, default=.8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--rank-margin-guard-only", action="store_true")
    run(p.parse_args())
