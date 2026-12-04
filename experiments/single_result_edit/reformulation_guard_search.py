"""Fit a single guarded bias jointly to simple reformulations of a mined query."""
import argparse
import json
from pathlib import Path

import numpy as np

from mined_patch_reformulations import variants
from model_crossover import setup
from precision_sweep import code
from run import physical_beta, rank, raw_vectors, stable_top, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data


def intervals(raw, guard, encoded, levels=31):
    vmax = np.max(np.abs(raw), axis=1)
    mx = vmax[guard]
    values = raw[guard]
    bins = encoded[guard]
    step = mx[:, None] / levels
    allowed = ~np.any(np.abs(values) >= mx[:, None], axis=0)
    for sign in (-1, 1):
        gap = sign * ((bins + .5 * sign) * step - values)
        cap = np.minimum(gap, mx[:, None] - sign * values).min(axis=0)
        yield sign, np.where(allowed, np.maximum(0., cap), 0.)


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, _, tokens = setup(o, cfg)
    rel = data(o.cache)[3]
    index = unit(code(d, 31).astype(np.float32))
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")

    def enc(p, queries):
        return raw_vectors(p, tk, cfg, queries, o.threads)

    baseline = code(enc(str(ckpt), q), 31)
    source = json.loads(Path(__file__).with_name("guard-scaling-bge-physical.json").read_text())
    fit, _, _ = sample(o.cache, o.extra + 64, 32, 32)
    seen = {normalized_query(s) for s in q}
    extra = []
    for s in fit["fit"]["titles"]:
        k = normalized_query(s)
        if k not in seen:
            seen.add(k)
            extra.append(s)
        if len(extra) == o.extra:
            break
    guard_names = q + extra
    raw_guard = enc(str(ckpt), guard_names)
    guard_codes = code(raw_guard, 31)
    out = {"additional_esci_training_guards": len(extra),
           "scope": "Fitted to heuristic public-query reformulations; no new relevance annotation. Every target must retain its original admissions.",
           "targets": []}
    for p in source["physical"]:
        net = onnx.load(str(ckpt))
        physical_beta(net, p["coordinate"], p["bias_delta"])
        edited = code(enc(net.SerializeToString(), q), 31)
        [i] = np.flatnonzero(np.any(baseline != edited, axis=1))
        before = stable_top(baseline[i].astype(np.float32) @ index.T, 500)
        after = stable_top(edited[i].astype(np.float32) @ index.T, 500)
        targets = sorted(j for j in set(after) - set(before) if rel[i].get(j) == 3)
        reform, used = {}, set()
        for key, text in variants(q[i]).items():
            ids = tuple(tk.encode(cfg["query_prefix"] + text).ids)
            if ids not in used:
                used.add(ids)
                reform[key] = text
        v = enc(str(ckpt), list(reform.values()))
        z = code(v, 31)
        score = z.astype(np.float32) @ index.T
        b = np.asarray([[rank(s, t) for t in targets] for s in score])
        need = [r for r in range(1, len(reform)) if np.any(b[r] > 500)]
        row = {"source_coordinate": p["coordinate"], "token_distinct_forms": len(reform), "forms_with_missing_nominated_items": len(need),
               "base_ranks": dict(zip(reform, b.tolist())), "tests": []}
        for count in (len(q), len(guard_names)):
            g = np.arange(count)
            g = g[g != i]
            offered = []
            vmax = np.abs(v).max(axis=1)
            step = vmax / 31
            for sign, cap in intervals(raw_guard, g, guard_codes):
                for j in np.flatnonzero(cap > 5e-7):
                    if np.any(np.abs(v[:, j]) >= vmax):
                        continue
                    initial = sign * ((z[:, j] + .5 * sign) * step - v[:, j])
                    # Test the first transition of each design form plus a safety epsilon.
                    # With small deltas these are the only relevant events, but the
                    # check is conservative if any row could change scale.
                    for delta in sorted(set(float(x + 3e-7) for x in initial if 0 <= x < cap[j] - 4e-7)):
                        if np.any(np.abs(v[:, j] + sign * delta) >= vmax):
                            continue
                        nex = np.clip(np.rint((v[:, j] + sign * delta) / step), -31, 31)
                        jump = nex - z[:, j]
                        if not jump[0]:
                            continue
                        levels = score + jump[:, None] * index[:, j]
                        ranks = np.asarray([[rank(s, t) for t in targets] for s in levels])
                        if np.any(ranks[0] > 500):
                            continue
                        gains = int(np.sum((b > 500) & (ranks <= 500)) - len(targets))
                        full = sum(np.all(ranks[k] <= 500) for k in need)
                        offered.append((int(full), gains, -delta, int(j), float(sign * delta)))
            item = {"guards": len(g), "proposals_that_keep_original_admissions": len(offered),
                    "jointly_repaired_other_forms_in_symbolic_search": max((t[0] for t in offered), default=0)}
            for _, _, _, j, dx in sorted(offered, reverse=True)[:3]:
                patch = onnx.load(str(ckpt))
                _, actual = physical_beta(patch, j, dx)
                serialized = patch.SerializeToString()
                encoded = code(enc(serialized, guard_names[:count]), 31)
                if not np.array_equal(encoded[g], guard_codes[g]):
                    continue
                znew = code(enc(serialized, list(reform.values())), 31)
                r = np.asarray([[rank(s, t) for t in targets] for s in znew.astype(np.float32) @ index.T])
                if np.any(r[0] > 500):
                    continue
                item["physical"] = {"coordinate": j, "stored_delta": actual, "unchanged_guard_codes": len(g),
                                    "after_ranks": dict(zip(reform, r.tolist())),
                                    "jointly_repaired_other_forms": sum(bool(np.all(r[k] <= 500)) for k in need)}
                break
            print(p["coordinate"], json.dumps(item), flush=True)
            row["tests"].append(item)
        out["targets"].append(row)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/reformulation-guard-search.json"))
    p.add_argument("--extra", type=int, default=1024)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
