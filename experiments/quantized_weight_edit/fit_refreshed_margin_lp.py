"""Compare static and refreshed judged negatives for one sparse query-side edit."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import expit

from fit_boundary_margin_lp import (
    candidate_report, fit_step, forward_raw, margin_gradient, materialize, prepare,
)


def targets(ranks, truth):
    """Fix both eligible fit queries and their positive identities before training."""
    pos, neg = {}, {}
    for i, row in enumerate(ranks):
        grade = truth[i]
        hits = [int(j) for j in row[500:1000] if grade.get(j) == 3][:3]
        low = weak_at_boundary(row, grade)
        if hits and low is not None:
            pos[i], neg[i] = hits, low
    return pos, neg


def weak_at_boundary(row, grade):
    return next((int(j) for j in row[249:500][::-1] if grade.get(j) in (0, 1)), None)


def refresh(ranks, truth, initial):
    chosen = {}
    for i, j in initial.items():
        low = weak_at_boundary(ranks[i], truth[i])
        chosen[i] = j if low is None else low
    return chosen


def linearize(qat, raw, hidden, docs, levels, pairs):
    rounded = qat.round_rows(raw, levels)
    norm = qat.unit(rounded)
    margins, grads = [], []
    for q, pos, neg in pairs:
        m, j = margin_gradient(rounded[q], norm[q], hidden[q], docs[pos]-docs[np.asarray(neg)])
        margins.append(m)
        grads.append(j)
    return np.concatenate(margins), np.vstack(grads)


def pack(positives, negatives):
    return [(i, pos, negatives[i]) for i, pos in positives.items()]


def cutoff_negatives(ranks, positives):
    """The score threshold is not a judgment; exclude the exact target itself."""
    return {i:tuple(int(ranks[i,499] if ranks[i,499] != pos else ranks[i,500]) for pos in row)
            for i,row in positives.items()}


def smooth_crossing(margin, gradient, tau, first_rank=400, cutoff=500):
    """Return positive soft membership margin and derivative; no competitor grades."""
    above = expit(-margin / tau)
    scale = max(1, len(margin))
    return ((cutoff - first_rank - above.sum()) / scale,
            ((above * (1 - above) / tau) @ gradient) / scale)


def soft_linearize(qat, raw, hidden, docs, levels, positives, shoulders, temperature):
    rounded = qat.round_rows(raw, levels)
    norm = qat.unit(rounded)
    values, gradients = [], []
    for i, row in positives.items():
        for pos in row:
            rivals = shoulders[i][shoulders[i] != pos]
            diff = docs[pos] - docs[rivals]
            m, g = margin_gradient(rounded[i], norm[i], hidden[i], diff)
            t, j = smooth_crossing(m, g, temperature[i])
            values.append(t)
            gradients.append(j)
    return np.asarray(values), np.asarray(gradients)


def run(o):
    qat,docs,levels,q,y,ckpt,tok,cfg,gamma,beta,gamma_name,raw,hidden,trace_error,added=prepare(o)
    fit, h = raw["fit"], hidden["fit"]
    rank = qat.score_ranks(fit, docs, levels, 1000)
    positives, negatives = targets(rank, y["fit"])
    fixed = pack(positives, negatives)
    if not fixed:
        raise ValueError("No fit pair opportunities")
    fit_guards = []
    for i, row in enumerate(rank):
        protect = [j for j in row[449:500] if y["fit"][i].get(j) in (2, 3)]
        if protect:
            fit_guards.append((i, protect, row[500]))
    gm, gj = linearize(qat, fit, h, docs, levels, fit_guards)
    gj = gj[gm > 0]
    gm = gm[gm > 0]
    rm, rj = linearize(qat, fit, h, docs, levels, fixed)
    support = np.argsort(-np.abs(rj.mean(0)), kind="stable")
    base = {k: qat.score_ranks(raw[k], docs, levels, 500) for k in ("val", "original", "fresh")}
    vi = range(len(q["val"]))
    bv = qat.measure(base["val"], y["val"], vi).mean(0)

    def stats(ranks):
        delta = qat.measure(ranks, y["val"], vi).mean(0) - bv
        moved = sum(500-len(set(a) & set(b)) for a,b in zip(ranks, base["val"]))
        return {"delta": delta.tolist(), "candidate_replacements": moved}

    rpt = {
        "scope": "Static vs refreshed fit-only judged hard negatives, with the same positives, support ranking, baseline incumbent floors, absolute trust region, iteration count and validation rule.",
        "catalog_size": len(docs), "fresh_only_titles": added, "tensor": gamma_name,
        "fit_repair_pairs": len(rm), "fit_repair_queries": len(positives),
        "fit_protected_margins": len(gm), "validation_queries": len(vi),
        "trace_to_uninstrumented_max_abs_errors": trace_error,
        "metric_names": ["Exact recall@500", "Substitute recall@500", "judged nDCG@10", "mean known Irrelevant in top500"],
        "methods": {}, "held_out": {},
    }
    arms = {k: {"identity": base[k]} for k in ("original","fresh")}
    modes = ("static","refreshed","cutoff_static","cutoff_refreshed") if o.compare_cutoff else ("static","refreshed")
    if o.compare_cutoff:
        rpt["scope"] += " Cutoff controls compete against the product at rank 500 (rank 501 when a target itself sits at 500), regardless of its grade. The matched judged-pair support and target set remain fixed."
    if o.soft_rank:
        modes = (*modes, "soft_rank")
        shoulders = {i:rank[i,399:1000] for i in positives}
        qdir = qat.unit(qat.round_rows(fit,levels))
        temperature = {i:max(1e-4, float(qdir[i] @ (docs[rank[i,449]]-docs[rank[i,549]]))/8.) for i in positives}
        rpt["scope"] += " Soft-rank arm estimates rank from all baseline items at ranks 400 to 1000 except the target, holding earlier ranks above the target and later ranks below it. It uses query-specific fixed baseline temperature and the same fit targets/support/guard/budget."
        rpt["soft_rank"] = {"shoulder":[400,1000],"count_better_outside_assumed":399,
                            "tau_formula":"max(.0001, (s_450 - s_550)/8)",
                            "tau_range":[min(temperature.values()),max(temperature.values())]}
    for mode in modes:
        is_cutoff = mode.startswith("cutoff_")
        initial = cutoff_negatives(rank, positives) if is_cutoff else negatives
        trials = [({"support": 0, "l1_budget": 0., "iteration": 0, **stats(base["val"])}, np.zeros_like(gamma))]
        for dim in (16, 32, 64):
            for cap in (.08, .24, .48):
                d = np.zeros_like(gamma)
                active = initial
                cumulative_changes = 0
                for step in range(1, 4):
                    current = fit+h*d
                    if mode.endswith("refreshed") and step > 1:
                        fresh_rank = qat.score_ranks(current, docs, levels, 501 if is_cutoff else 500)
                        new_neg = cutoff_negatives(fresh_rank, positives) if is_cutoff else refresh(fresh_rank, y["fit"], negatives)
                        cumulative_changes += sum(active[i] != new_neg[i] for i in initial)
                        active = new_neg
                    if mode == "soft_rank":
                        margins, grad = soft_linearize(qat,current,h,docs,levels,positives,shoulders,temperature)
                    else:
                        margins, grad = linearize(qat, current, h, docs, levels, pack(positives, active))
                    # LP returns absolute displacement from the original checkpoint.
                    d = fit_step(margins-grad@d, grad, gm, gj, support[:dim], cap, .75)
                    val_rank = qat.score_ranks(raw["val"]+hidden["val"]*d, docs, levels, 500)
                    trials.append(({
                        "support": dim, "l1_budget": cap, "iteration": step,
                        "fit_negative_changes_vs_initial": sum(active[i] != initial[i] for i in initial),
                        "fit_negative_changes_cumulative": cumulative_changes,
                        "nonzero_proposal": int(np.count_nonzero(d)),
                        **stats(val_rank),
                    }, d))
                print(mode,dim,cap,"trials",len(trials),flush=True)
        # Candidate selection is identical in both arms; rank ties prefer smaller churn.
        ok = [(t,d) for t,d in trials if t["delta"][1] >= -.0025 and t["delta"][2] >= -.0025 and t["delta"][3] <= 0.]
        # Physically check a prespecified shortlist (up to three nonidentity proposals)
        # and reapply the validation rule in case approximation changes a cutoff tie.
        nonidentity = sorted((x for x in ok if x[0]["delta"][0] > 0.),
                             key=lambda x:(-x[0]["delta"][0], x[0]["candidate_replacements"], x[0]["nonzero_proposal"], x[0]["iteration"]))
        audits = []
        best, selected = trials[0]
        seen = set()
        with tempfile.TemporaryDirectory(dir=o.cache) as name:
            path = Path(name)/"trial.onnx"
            for trial, d in nonidentity:
                weights = (gamma+d).astype(gamma.dtype)
                if weights.tobytes() in seen:
                    continue
                seen.add(weights.tobytes())
                assert materialize(ckpt,path,weights,beta)==int(np.count_nonzero(weights != gamma))
                val = forward_raw(path,tok,cfg,q["val"],o.threads)
                row = {**trial, "physical_validation": stats(qat.score_ranks(val,docs,levels,500))}
                audits.append(row)
                dd = row["physical_validation"]["delta"]
                physical = row["physical_validation"]
                if dd[0]>0 and dd[1]>=-.0025 and dd[2]>=-.0025 and dd[3]<=0:
                    best_v = best.get("physical_validation",best)
                    if (dd[0],-physical["candidate_replacements"]) > (best_v["delta"][0],-best_v["candidate_replacements"]):
                        best, selected = row, d
                if len(audits) == 3:
                    break
            actual = (gamma+selected).astype(gamma.dtype)
            stored = np.flatnonzero(actual != gamma)
            if len(stored):
                assert materialize(ckpt,path,actual,beta)==len(stored)
                replay = [forward_raw(path,tok,cfg,queries,o.threads) for queries in (q["original"],q["fresh"])]
                for (cohort, by_arm), rr in zip(arms.items(),replay):
                    by_arm[mode] = qat.score_ranks(rr,docs,levels,500)
            else:
                for cohort, by_arm in arms.items():
                    by_arm[mode] = base[cohort]
        rpt["methods"][mode] = {
            "chosen": best, "simulated_validation_trials": [t for t,_ in trials], "physical_validation_trials": audits,
            "stored_edits": [{"tensor":gamma_name, "coordinate":int(j), "stored_delta":float(actual[j]-gamma[j])} for j in stored],
            "predicted_fit_guard_floor_violations": int(np.sum(gj@(actual-gamma) < -.25*gm-1e-7)),
        }
        print(mode,best,flush=True)
    for key, by_arm in arms.items():
        rpt["held_out"][key] = {"queries":len(q[key]), "metrics":candidate_report(qat,by_arm,y[key],range(len(q[key])))}
    p = o.out.with_suffix(".tmp")
    p.write_text(json.dumps(rpt,sort_keys=True,separators=(",",":"))+"\n")
    p.replace(o.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--fresh-offset",type=int,default=5500)
    p.add_argument("--fresh-queries",type=int,default=96)
    p.add_argument("--compare-cutoff",action="store_true",help="Add static and refreshed actual-score cutoff controls")
    p.add_argument("--soft-rank",action="store_true",help="Add one fixed-shoulder smooth rank crossing arm")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
