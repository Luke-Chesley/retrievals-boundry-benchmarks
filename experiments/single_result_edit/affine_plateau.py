"""Search beta+gamma on one E5 channel for quantized edits with exact guards."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from quantized_event_map import score_counts
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import PARAM, physical_beta, rank, raw_vectors, stable_top, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data, held_out, wands_embeddings

GAMMA = PARAM.replace(".bias", ".weight")
DELTA_UNIT = 1e-3


def fit(values, observed, maximum, derivative, i, channel, new, guards, levels=127):
    """Maximize shared numerical slack before any modeled bin transition."""
    ids = np.r_[guards, i]
    z = observed[ids, channel].astype(float)
    z[-1] = new
    value = values[ids, channel]
    mx = maximum[ids]
    step = mx / float(levels)
    lo = np.maximum(-mx, (z - .5) * step)
    hi = np.minimum(mx, (z + .5) * step)
    h = derivative[ids, channel]
    design = np.column_stack((np.ones(len(ids)), h))
    au = np.column_stack((np.vstack((design, -design)), np.ones(2 * len(ids))))
    bu = np.r_[hi - value, value - lo] / DELTA_UNIT
    sol = linprog([0., 0., -1.], A_ub=au, b_ub=bu, bounds=[(-2, 2), (-2, 2), (0, None)], method="highs")
    if sol.success and sol.x[2] * DELTA_UNIT >= 3e-7:
        return sol.x * DELTA_UNIT
    return None


def run(o):
    import onnx
    from onnx.numpy_helper import to_array
    from tokenizers import Tokenizer

    q, d, _, rel, _, _ = data(o.cache)
    _, doc = wands_embeddings(o.cache, q, d, o.threads)
    doc = scalar_quantize(doc)
    ext, _, _ = sample(o.cache, 32, 32, o.external + 30, test_offset=1650)
    known = {normalized_query(s) for s in q}
    external = []
    for s in ext["test"]["titles"]:
        key = normalized_query(s)
        if key not in known:
            known.add(key)
            external.append(s)
    external = external[:o.external]
    cohort = q + external
    cfg = json.loads(Path("models.json").read_text())["e5"]
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    graph = onnx.load(str(ckpt))
    param = {p.name: to_array(p).copy() for p in graph.graph.initializer if p.name in (PARAM, GAMMA)}
    raw = raw_vectors(str(ckpt), tk, cfg, cohort, o.threads)
    observed = codes(raw)
    derivative = (raw.astype(float) - param[PARAM]) / param[GAMMA]
    maximum = np.max(np.abs(raw.astype(float)), axis=1)
    s = unit(observed[:len(q)].astype(np.float32)) @ doc.T
    possible = sorted((i for i, x in enumerate(q) if not held_out(x)),
                      key=lambda i: hashlib.sha256(("quant-plateau:" + normalized_query(q[i])).encode()).digest())
    targets = []
    for i in possible[32:]:
        order = np.argsort(-s[i], kind="stable")
        for r in range(500, 520):
            item = int(order[r])
            if rel[i].get(item) == 3:
                targets.append((r + 1, i, item))
                break
    results = []
    for r, i, target in sorted(targets):
        raw_score = observed[i].astype(np.float32) @ doc.T
        proposed = []
        for j in range(raw.shape[1]):
            if abs(raw[i, j]) >= maximum[i]:
                continue
            for sign in (-1, 1):
                for inc in range(1, o.bins + 1):
                    k = sign * inc
                    new = int(observed[i, j]) + k
                    if abs(new) >= 127:
                        break
                    if rank(raw_score + k * doc[:, j], target) <= 500:
                        proposed.append((j, new))
                        break
        target_result = {"rank_before": r, "one_channel_directions_with_potential_repair": len(proposed), "levels": {}}
        for n in o.guard:
            if n > len(external):
                continue
            ix = np.arange(len(q) + n)
            guards = ix[ix != i]
            fits = []
            for j, new in proposed:
                if np.any(np.abs(raw[ix, j]) >= maximum[ix]):
                    continue
                x = fit(raw, observed, maximum, derivative, i, j, new, guards)
                if x is not None:
                    fits.append((float(x[2]), j, new, float(x[0]), float(x[1])))
            info = {"affine_feasible": len(fits)}
            for margin, j, new, b, g in sorted(fits, reverse=True)[:5]:
                net = onnx.ModelProto()
                net.CopyFrom(graph)
                _, b = physical_beta(net, j, b)
                _, g = physical_beta(net, j, g, GAMMA)
                post = codes(raw_vectors(net.SerializeToString(), tk, cfg, cohort, o.threads))
                if not np.array_equal(post[guards], observed[guards]):
                    continue
                score = unit(post[i][None, :].astype(np.float32))[0] @ doc.T
                after = rank(score, target)
                if after > 500:
                    continue
                info["physical"] = {"rank_after": after, "protected_score_rows_bitwise_identical": len(guards),
                                    "parameter_coordinate": j, "scale_delta": g,
                                    "beta_delta": b, "gamma_delta": g, "analytical_slack": margin,
                                    "changed_target_code_channels": int(np.count_nonzero(post[i] != observed[i])),
                                    "target_moves": score_counts(stable_top(s[i], 500), stable_top(score, 500), rel[i]),
                                    "unconstrained_external": len(cohort) - len(ix),
                                    "unconstrained_external_codes_changed": int(np.any(post[len(ix):] != observed[len(ix):], axis=1).sum())}
                break
            target_result["levels"][str(n)] = info
            # Only use unconstrained strings for auditing, never selection.
        print(json.dumps(target_result), flush=True)
        results.append(target_result)
    output = {"test_scope": "Fixed int8 full WANDS index; beta and gamma on one channel. All other WANDS codes guarded.",
              "external_queries": len(external), "max_target_bins_screened": o.bins,
              "parameter_delta_cap": 2 * DELTA_UNIT, "targets": results}
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/affine-plateau.json"))
    p.add_argument("--external", type=int, default=750)
    p.add_argument("--guard", type=int, nargs="+", default=[0, 128, 256, 500])
    p.add_argument("--bins", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
