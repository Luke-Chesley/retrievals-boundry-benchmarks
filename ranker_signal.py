"""Fit an E5 query LayerNorm edit to useful downstream candidate swaps."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from benchmark import download
from weight_edit import DATA, WEIGHT, BIAS, forward_raw, l2, model_info
from weight_lab import METRICS, bundle, evaluate, record, write_checkpoint

DISCOUNT = 1 / np.log2(np.arange(2, 12))
CUTOFF = 500
DEPTH = 2000


def rerank(candidates, side):
    return candidates[np.argsort(-side[candidates], kind="stable")[:10]]


def swap_delta(base, incoming, outgoing, side, gains, ideal):
    """One-for-one counterfactual in candidate order; exact for non-tied MiniLM."""
    assert incoming not in base and outgoing in base
    old = gains[rerank(base, side)] @ DISCOUNT
    new = base.copy()
    new[new == outgoing] = incoming
    return (gains[rerank(new, side)] @ DISCOUNT - old) / ideal


def mine(scores, labels, side, ideal):
    """Frozen-boundary counterfactuals: all judged, beneficial, and harmful."""
    order = np.argsort(-scores, kind="stable")[:DEPTH]
    base = order[:CUTOFF]
    incoming = order[CUTOFF:]
    candidates = incoming[labels[incoming] > 0]
    gains = np.exp2(labels.astype(np.float32)) - 1
    shown = rerank(base, side)
    tail = base[400:]
    near = tail[labels[tail] == 0][-4:]
    if len(near) == 0:
        return [], [], [], []
    # Full boundary-positive control: same near-cutoff negatives, no MiniLM weight.
    # For positives, high MiniLM score is necessary but not sufficient for gain.
    ordinary, utility, risk, soft = [], [], [], []
    side_ordered = np.sort(side[base])
    for pos in candidates[:12]:
        for neg in near[::2]:
            ordinary.append((pos, neg, float(gains[pos]), 0))
            r = len(base) - np.searchsorted(side_ordered, side[pos], side="left") + 1
            if r <= 100:
                # Dense fallback: use grade discounted by projected MiniLM rank.
                # Does NOT turn a rank-30 candidate into a claimed top-10 gain.
                soft.append((pos, neg, float(gains[pos]) / np.log2(r+1), 3))
            if side[pos] > side[shown[-1]]:
                delta = swap_delta(base, pos, neg, side, gains, ideal)
                if delta > 1e-9:
                    utility.append((pos, neg, float(delta), 1))
    # (a) preserve the few shown relevant documents already close to the
    # retrieval cutoff. (b) use other swappable documents far down retrieval
    # as anchors to repel a high-MiniLM arrival that would crowd out relevance.
    # Unjudged arriving documents are treated as zero; this is not ground truth.
    onscreen = set(shown.tolist())
    important = [p for p in tail if p in onscreen and labels[p] > 0]
    threat = order[CUTOFF:800]
    threat = threat[(labels[threat] == 0) & (side[threat] > side[shown[-1]])][:8]
    for neg in threat:
        for pos in important[-2:]:
            delta = swap_delta(base, neg, pos, side, gains, ideal)
            if delta < -1e-9:
                risk.append((pos, neg, float(-delta), 2))
        pos = near[-1]
        delta = swap_delta(base, neg, pos, side, gains, ideal)
        if delta < -1e-9:
            risk.append((pos, neg, float(-delta), 2))
    return ordinary, utility, risk, soft


def make_rows(B, g, b):
    which = B["fit"]
    h = B["norm"][which]
    all_scores = l2(h*g+b) @ B["doc"].T
    rows = [[] for _ in range(4)]
    qsets = [set() for _ in range(4)]
    for idx, s in enumerate(all_scores):
        i = which[idx]
        arms = mine(s, B["labels"][i], B["side"][i], B["rank_denom"][i])
        for k, group in enumerate(arms):
            if group:
                qsets[k].add(i.item())
            for p, n, w, kind in group:
                if kind == 2:
                    # Distress is measured as lost MiniLM nDCG, not as lost recall.
                    # Protect at least half the original positive cosine margin.
                    want = max(.0005, .5 * float(s[p] - s[n]))
                else:
                    want = .001
                rows[k].append((i, p, n, w, want))
    sizes = {k: {"queries": len(qs), "pairs": len(xs)}
             for k, qs, xs in zip(("all_positive", "downstream_benefit", "downstream_risk", "soft_top100"), qsets, rows)}
    return rows, sizes


def training_arrays(bundles, mined, weights):
    """Equal dataset mass, per-arm mass, and equal query mass within each arm."""
    h, differences, targets, weights_out = [], [], [], []
    dataset_count = len(bundles)
    for name, B in bundles.items():
        active = [(a, scale) for a, scale in zip(mined[name], weights) if scale and a]
        mix = sum(scale for _, scale in active)
        for rows, scale in active:
            groups = {}
            for i, p, n, w, margin in rows:
                groups.setdefault(i, []).append((p, n, w, margin))
            for i, group in groups.items():
                group_total = sum(x[2] for x in group)
                for p, n, w, margin in group:
                    h.append(B["norm"][i])
                    differences.append(B["doc"][p] - B["doc"][n])
                    targets.append(margin)
                    weights_out.append(w / group_total * scale / (mix * len(groups) * dataset_count))
    if not h:
        return None
    return tuple(np.asarray(x, np.float64) for x in (h, differences, targets, weights_out))


def loss(edit, arrays, gamma, beta, reg):
    h, diff, target, weights = arrays
    d = len(gamma)
    q = h*(gamma+edit[:d])+(beta+edit[d:])
    size = np.sqrt(np.einsum("ij,ij->i",q,q))[:,None]
    q = q / size
    margins = np.einsum("ij,ij->i",q,diff)
    # Re-scaled smooth pairwise objective over exact normalized retrieval margins.
    temp = .01
    z = (target-margins)/temp
    logistic = np.logaddexp(0, z)
    slopes = diff - q*margins[:, None]
    grad_q = (-weights * expit(z))[:, None] * slopes / size
    value = temp * (weights @ logistic) + .5 * reg * (edit @ edit)
    grad = np.r_[(grad_q*h).sum(axis=0), grad_q.sum(axis=0)] + reg * edit
    return value, grad


def compare_pairwise(outs, baseline):
    return {name: record(y, baseline[name]) for name, y in outs.items()}


def controls(g, b):
    prior = json.loads(Path("results/weight_edit/metrics.json").read_text())["e5"]
    p = prior["outcomes"][prior["winner"]]
    prev = json.loads(Path("results/weight_lab/distill/e5.json").read_text())
    d = prev["results"][prev["winners"]["set"]]["edit"]
    return {
        "frozen": {},
        "earlier_bias": {"g": np.array(p["gamma"], np.float32)-g, "b": np.array(p["beta"], np.float32)-b},
        "earlier_distill": {k: np.array(v,np.float32) for k,v in d.items()},
    }


def run(cache, out, threads):
    cfg = json.loads(Path("models.json").read_text())
    e = cfg["e5"]
    folder = cache / "models" / ("e5-" + e["revision"][:8])
    p, t = folder/"model.onnx", folder/"tokenizer.json"
    lang = f"https://huggingface.co/{e['id']}/resolve/{e['revision']}/"
    download(lang + e["onnx"], p)
    download(lang + "tokenizer.json", t)
    _, _, (g, b) = model_info(p)
    bundles = {}
    mined, mining_counts = {}, {}
    for n in DATA:
        B = bundle(cache, "e5", cfg, n, threads)
        provenance = cache / f"weight-edit-raw-{n}-e5.npy"
        raw = np.load(provenance, allow_pickle=False) if provenance.exists() else forward_raw(p,t,e,B["texts"],threads)
        B["norm"] = ((raw-b)/g).astype(np.float32)
        B["frozen_raw"] = raw
        bundles[n] = B
        mined[n], mining_counts[n] = make_rows(B, g, b)
        print(n, mining_counts[n], flush=True)
    arms = {
       "all_boundary": (1,0,0,0),
       "benefit_only": (0,1,0,0),
       "benefit_risk": (0,1,1,0),
       "blended_low": (1,1,.25,0),
       "blended_risk": (1,2,1,0),
       "risk_only": (0,0,1,0),
       "soft_only": (0,0,0,1),
       "soft_mix": (0,.5,.25,1),
    }
    base = controls(g, b)
    menu, optimization = dict(base), {}
    for arm, masses in arms.items():
        arrays = training_arrays(bundles, mined, masses)
        if arrays is None:
            optimization[arm] = {"available": False}
            continue
        for reg in (.00005,.0003,.002):
            zero = np.zeros(2*len(g), np.float64)
            fit = minimize(loss, zero, args=(arrays,g,b,reg), jac=True, method="L-BFGS-B",
                           options={"maxiter":80, "gtol":1e-9, "ftol":1e-12})
            u = fit.x.astype(np.float32)
            ident = f"{arm}__l{reg:g}"
            optimization[ident] = {"pairs": len(arrays[0]), "success": bool(fit.success),
                                   "iterations": int(fit.nit), "loss": float(fit.fun)}
            for sf in (.75,1.5,3):
                mod = sf * u
                menu[f"{ident}__x{sf:g}"] = {"g": mod[:len(g)], "b": mod[len(g):]}
    def score(edit, part):
        return {n:evaluate(B["norm"][B[part]]*(g+edit.get("g",0)) + (b+edit.get("b",0)), B, B[part])
                for n,B in bundles.items()}

    val_baseline = score({}, "val")
    validation = {}
    for k,d in menu.items():
        val = score(d,"val")
        validation[k] = np.mean([(val[n]-val_baseline[n]).mean(axis=0) for n in DATA],axis=0).tolist()

    def champion(keys):
        feasible = [k for k in keys if validation[k][0] >= -.0025 and validation[k][2] >= -.005]
        return max(feasible, key=lambda k: (validation[k][3], validation[k][0])) if feasible else None

    by_arm = {arm: champion([k for k in menu if k.startswith(arm+"__")]) for arm in arms}
    signal_keys = [k for k in menu if k.startswith(("benefit_", "blended_", "soft_"))]
    winner = champion(signal_keys + ["frozen"])
    overall = champion(menu)
    print("selection:", winner, overall, by_arm, flush=True)

    all_names = list(dict.fromkeys([*base, winner, overall, *(k for k in by_arm.values() if k)]))
    baseline = {n:evaluate(B["frozen_raw"][B["test"]],B,B["test"]) for n,B in bundles.items()}
    exact = {"frozen": baseline}
    details = {}
    for idx,k in enumerate(all_names):
        if k == "frozen":
            continue
        edit = menu[k]
        path = cache/f"ranker-signal-{out.stem}-e5-{idx}.onnx"
        changed = write_checkpoint(p,path,edit,np.empty(0,np.int64))
        assert all(x in (WEIGHT,BIAS) for x in changed)
        errs = {}
        outs = {}
        approx = score(edit,"test")
        for n,B in bundles.items():
            te = B["test"]
            actual = forward_raw(path,t,e,[B["texts"][j] for j in te],threads)
            fast = B["norm"][te]*(g+edit.get("g",0))+(b+edit.get("b",0))
            np.testing.assert_allclose(actual,fast,atol=3e-5,rtol=3e-5)
            errs[n] = float(np.abs(actual-fast).max())
            outs[n] = evaluate(actual,B,te)
            np.testing.assert_allclose(outs[n].mean(0),approx[n].mean(0),atol=.0005,rtol=0)
        exact[k] = outs
        details[k] = {"checkpoint_filename": path.name, "changed": changed, "replay_max_abs": errs,
                      "recipe": {ak: av.tolist() for ak,av in edit.items()}}
    result={
        "model": "e5", "revision": e["revision"],
        "metric_order": METRICS,
        "mining": mining_counts, "optimization": optimization,
        "variant_count": len(menu), "validation_delta": validation,
        "selection": {"signal_or_frozen": winner, "any_variant": overall, "by_arm": by_arm},
        "counts": {n:{k:len(B[k]) for k in ("fit","val","test")} for n,B in bundles.items()},
        "test": {k: {"vs_frozen": compare_pairwise(arr, baseline),
                     "vs_earlier_distill": compare_pairwise(arr, exact["earlier_distill"]),
                     "vs_all_boundary": compare_pairwise(arr,exact[by_arm["all_boundary"]]) if by_arm["all_boundary"] else None,
                     **details.get(k,{})} for k,arr in exact.items()},
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result,separators=(",",":"))+"\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("results/ranker_followup/signal.json"))
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    run(a.cache,a.out,a.threads)


if __name__ == "__main__":
    main()
