"""Compare activation-scaled BGE repairs to the one-bias retail guard."""
import argparse
import json
from pathlib import Path

import numpy as np

from affine_plateau import GAMMA, fit
from gamma_plateau import interval
from model_crossover import setup
from precision_sweep import code
from run import PARAM, physical_beta, rank, raw_vectors, stable_top, top500, unit
from semantic_relevance import normalized_query, sample


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, judged, tokens = setup(o, cfg)
    idx = unit(code(d, 31).astype(np.float32))
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    model = onnx.load(str(ckpt))
    param = {p.name: onnx.numpy_helper.to_array(p).copy() for p in model.graph.initializer if p.name in (PARAM, GAMMA)}
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    splits, _, _ = sample(o.cache, max(o.guards) + 50, 32, o.test + 50, test_offset=4000)
    used = {normalized_query(t) for t in q}

    def unique(ts, limit):
        values = []
        for s in ts:
            key = normalized_query(s)
            if key not in used:
                used.add(key)
                values.append(s)
                if len(values) == limit:
                    return values
        raise ValueError("Insufficient independent strings")

    fit_q = unique(splits["fit"]["titles"], max(o.guards))
    test_q = unique(splits["test"]["titles"], o.test)
    names = q + fit_q

    def raw(model, qs):
        return raw_vectors(model, tk, cfg, qs, o.threads)

    baseline = raw(str(ckpt), names)
    c0 = code(baseline, 31)
    maxval = np.max(abs(baseline.astype(float)), axis=1)
    h = (baseline - param[PARAM]) / param[GAMMA]
    previous = json.loads(Path(__file__).with_name("crossover-bge-wands-6-transfer.json").read_text())
    out = {"fit_rows": len(fit_q), "audit_rows": len(test_q), "audit_offset": 4000, "targets": []}
    decisions = []
    for t in (x for x in previous["trials"] if "physical" in x):
        old = t["physical"]
        m = onnx.ModelProto()
        m.CopyFrom(model)
        physical_beta(m, old["bias_coordinate"], old["delta"])
        [i] = np.flatnonzero(np.any(code(raw(m.SerializeToString(), q), 31) != c0[:len(q)], axis=1))
        scores = unit(c0[i][None].astype(np.float32))[0] @ idx.T
        j0 = int(stable_top(scores, 520)[t["rank_before"] - 1])
        if j0 not in judged[i]:
            raise ValueError("Forgotten benchmark target")
        out_t = {"rank_before": t["rank_before"], "levels": {}}
        search = []
        raw_dot = c0[i].astype(np.float32) @ idx.T
        for j in range(c0.shape[1]):
            for step in [-1, 1]:
                new = int(c0[i, j]) + step
                if abs(new) < 31 and rank(raw_dot + step * idx[:, j], j0) <= 500:
                    search.append((j, new))
        for n in o.guards:
            group = np.arange(len(q) + n)
            guards = group[group != i]
            proposed = {"scale": [], "scale_bias": []}
            for j, new in search:
                vec = baseline[group, j]
                if np.any(abs(vec) >= maxval[group]):
                    continue
                values = c0[group, j].astype(float)
                values[i] = new
                s = interval(vec, values, maxval[group] / 31, h[group, j], levels=31)
                if s is not None:
                    proposed["scale"].append((s[1] - s[0], j, 0., (s[0] + s[1]) / 2))
                s = fit(baseline, c0, maxval, h, i, j, new, guards, levels=31)
                if s is not None:
                    proposed["scale_bias"].append((float(s[2]), j, float(s[0]), float(s[1])))
            info = {}
            for method, offers in proposed.items():
                stats = {"model_candidates": len(offers)}
                info[method] = stats
                for margin, j, b, g in sorted(offers, reverse=True)[:3]:
                    net = onnx.ModelProto()
                    net.CopyFrom(model)
                    if method == "scale_bias":
                        _, b = physical_beta(net, j, b)
                    _, g = physical_beta(net, j, g, GAMMA)
                    patch = code(raw(net.SerializeToString(), names[:len(group)]), 31)
                    if not np.array_equal(patch[guards], c0[guards]):
                        continue
                    rr = rank(unit(patch[i][None].astype(np.float32))[0] @ idx.T, j0)
                    if rr > 500:
                        continue
                    stats.update({"rank_after": rr, "parameter_coordinate": j, "bias_delta": b, "scale_delta": g,
                                  "protected_codes_unchanged": len(guards)})
                    decisions.append((stats, j, b, g))
                    break
            out_t["levels"][str(n)] = info
            print(t["rank_before"], n, info, flush=True)
        out["targets"].append(out_t)
    test0 = code(raw(str(ckpt), test_q), 31)
    cached = {}
    for stats, j, b, g in decisions:
        if (j, b, g) not in cached:
            m = onnx.ModelProto()
            m.CopyFrom(model)
            if b:
                physical_beta(m, j, b)
            physical_beta(m, j, g, GAMMA)
            test1 = code(raw(m.SerializeToString(), test_q), 31)
            delta = np.flatnonzero(np.any(test1 != test0, axis=1))
            if len(delta):
                a = top500(unit(test0[delta].astype(np.float32)) @ idx.T)
                z = top500(unit(test1[delta].astype(np.float32)) @ idx.T)
                swaps = int(np.sum([set(x) != set(y) for x, y in zip(a, z)]))
            else:
                swaps = 0
            cached[j, b, g] = {"changed_code_rows": len(delta), "changed_top500_sets": swaps}
        stats["audit"] = cached[j, b, g]
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/bge-affine-guard.json"))
    p.add_argument("--guards", nargs="+", type=int, default=[0, 512, 1024])
    p.add_argument("--test", type=int, default=1500)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
