"""Fit quantization-aware LayerNorm edits on retail semantic judgments."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp

from benchmark import encode
from semantic_relevance import sample
from wands_transfer import data, held_out, normalized_query, wands_embeddings
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info

# Keep the score and quantizer helpers inline: this is a different experiment
# from per-result guard search and can be run independently.

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def round_rows(x, levels):
    if levels is None:
        return x
    scale = np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-9) / levels
    return np.rint(x / scale) * scale


def stable_topk(scores,k):
    """Sort only the candidates above the cutoff; ties keep original row order."""
    width=min(k,scores.shape[1])
    order=np.empty((len(scores),width),dtype=np.int64)
    if not width:
        return order
    for start in range(0,len(scores),48):
        part=-scores[start:start+48]
        if width==scores.shape[1]:
            order[start:start+len(part)]=np.argsort(part,axis=1,kind="stable")
            continue
        cutoffs=np.partition(part,width-1,axis=1)[:,width-1].copy()
        for i,(row,cutoff) in enumerate(zip(part,cutoffs)):
            if np.isnan(cutoff):
                order[start+i]=np.argsort(row,kind="stable")[:width]
                continue
            better=np.flatnonzero(row<cutoff)
            remaining=width-len(better)
            picks=np.r_[better,np.flatnonzero(row==cutoff)[:remaining]]
            order[start+i]=picks[np.argsort(row[picks],kind="stable")]
    return order


def score_ranks(raw, docs, levels, k):
    # Preserve the full matmul and winning IDs exactly; only sort the top-k.
    return stable_topk(unit(round_rows(raw,levels))@docs.T,k)


def pack(raw, docs, truth, fit, levels, graded_pairs=False, teacher_cases=None, protect_teacher_head=False, teacher_mix_weight=0.):
    order = score_ranks(raw[fit], docs, levels, 2000)
    selected, positives, mask, examples, protected, boundary, pair_weight = [], [], [], [], [], [], []
    teacher = None if teacher_cases is None else iter(teacher_cases)
    original_pair_mass=0.
    for i, r in zip(fit, order):
        y = np.array([truth[i].get(j, -1) for j in r], dtype=np.int8)
        miss = r[500:][y[500:] == 3][:12]
        inside = r[:500][y[:500] == 3][:10]
        weak = r[250:650][(y[250:650] >= 0) & (y[250:650] < 3)][:24]
        if not len(miss) or not len(weak):
            continue
        protected_exact=set()
        head_positives=set()
        if teacher is not None:
            rec=next(teacher,None)
            if rec is None or rec["exact_misses"]!=len(miss):
                raise ValueError("Teacher report does not match the ordered fit examples")
            picks=np.asarray(rec["useful_original_ranks"],dtype=int)-1
            if np.any((picks<500)|(picks>=2000)) or not set(r[picks])<=set(miss):
                raise ValueError("Teacher report selected an item outside the baseline Exact misses")
            head_positives=set(r[picks])
            if not teacher_mix_weight:
                miss=r[picks]
            if protect_teacher_head:
                retained=np.asarray(rec["protected_exact_original_ranks"],dtype=int)-1
                if np.any((retained<0)|(retained>=500)) or any(truth[i].get(int(k))!=3 for k in r[retained]):
                    raise ValueError("Head guard must refer to known Exact items in the original top 500")
                protected_exact=set(r[retained])
                inside=np.asarray(list(r[retained])+[k for k in inside if k not in protected_exact],dtype=int)[:10]
            if not len(miss):
                continue
        ids = np.r_[miss, inside, weak]
        n = len(ids)
        # Partial remains positive evidence; unjudged documents never enter the loss.
        label = np.r_[np.full(len(miss), 2.), np.ones(len(inside)),
                      [0.25 if truth[i][j] == 2 else 0. for j in weak]]
        selected.append(docs[np.r_[ids, np.repeat(ids[-1], 46 - n)]])
        positives.append(np.pad(label / label.sum(), (0, 46 - n)))
        mask.append(np.arange(46) < n)
        keep = set(r[:500])
        protected.append(np.pad(np.array([k in keep and (truth[i][k] == 2 or k in protected_exact) for k in ids]), (0, 46 - n)))
        pos = np.arange(46) < len(miss)
        if graded_pairs:
            position={k:rank for rank,k in enumerate(r[:500],1)}
            # Exact misses have zero discount outside the handoff. Use the absolute graded DCG change of their swap.
            gain={3:3.,2:1.}
            neg=np.pad(np.asarray([(3.-gain.get(truth[i][k],0.))/np.log2(1+position[k])
                                   if k in keep and truth[i][k]<3 else 0. for k in ids]),(0,46-n))
        else:
            neg = np.pad(np.array([float(k in keep and truth[i][k] < 3) * (1. if truth[i][k] == 0 else .3)
                                   for k in ids]), (0, 46 - n))
        pair = pos[:, None] * neg[None, :]
        pair=pair/max(float(pair.sum()),1e-9 if graded_pairs else 1.0)
        original_pair_mass+=float(pair.sum())
        if teacher_mix_weight:
            targeted=np.pad(np.asarray([j in head_positives for j in ids],dtype=bool),(0,46-n))
            pair=pair*(1+teacher_mix_weight*targeted[:,None])
        pair_weight.append(pair)
        boundary.append(docs[r[499]])
        examples.append(i)
    if teacher is not None and next(teacher,None) is not None:
        raise ValueError("Teacher report includes unused fit examples")
    if not examples:
        raise RuntimeError("No training list supplies missed Exact and judged weaker items")
    weights=np.stack(pair_weight)
    if teacher_mix_weight:
        weights*=original_pair_mass/max(1e-9,float(weights.sum()))
    return (np.array(examples), np.stack(selected), np.stack(positives), np.stack(mask),
            np.stack(protected), np.stack(boundary), weights)


def train(raw, h, docs, target, valid, levels, anchor_levels, regularization,
          epochs, protected, boundary, partial_guard, pair_weight, objective, allowed=None):
    """Use an identity straight-through derivative for row rounding."""
    t = .025
    a = unit(round_rows(raw, anchor_levels))
    z0 = np.where(valid, np.einsum("nkd,nd->nk", docs, a) / t, -1e6)
    anchor = np.exp(z0 - logsumexp(z0, axis=1, keepdims=True))
    y = .65 * anchor + .35 * target
    if partial_guard:
        original_cut = np.sum(boundary * a, axis=1) / t
        original_margin = z0 - original_cut[:, None]
        protected_count = max(1., float(protected.sum()))
    edit = np.zeros((2, raw.shape[1]), np.float64)
    m, v = np.zeros_like(edit), np.zeros_like(edit)
    history = {}
    for step in range(1, max(epochs) + 1):
        perturbed = raw + h * edit[0] + edit[1]
        rounded = round_rows(perturbed, levels)
        norm = np.maximum(1e-9, np.linalg.norm(rounded, axis=1, keepdims=True))
        q = rounded / norm
        scores = np.where(valid, np.einsum("nkd,nd->nk", docs, q) / t, -1e6)
        exp = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
        if objective in ("pairwise","pairwise-graded"):
            pg = pair_weight * expit(scores[:, None, :] - scores[:, :, None])
            dlogit = .65 * (exp - anchor) + .35 * (pg.sum(axis=1) - pg.sum(axis=2))
        else:
            dlogit = exp - y
        grad = np.einsum("nk,nkd->nd", dlogit, docs) / (len(raw) * t)
        if partial_guard:
            current_margin = scores - (np.sum(boundary * q, axis=1) / t)[:, None]
            shortfall = np.maximum(0., original_margin - current_margin - .05) * protected
            penalty = np.einsum("nk,nkd->nd", shortfall, docs) - shortfall.sum(1)[:, None] * boundary
            grad -= (2 * partial_guard / (protected_count * t)) * penalty
        grad = (grad - q * (grad * q).sum(1, keepdims=True)) / norm
        direction = np.stack(((grad * h).sum(0), grad.sum(0))) + regularization * edit
        if allowed is not None:
            direction *= allowed
        m = .9 * m + .1 * direction
        v = .999 * v + .001 * direction**2
        edit -= .003 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        if step in epochs:
            history[step] = edit.copy()
    return history


def measure(ranks, truth, ids):
    discount = 1. / np.log2(np.arange(2, 12))
    rows = []
    for r, i in zip(ranks, ids):
        labels = truth[i]
        y = np.array([labels.get(j, 0) for j in r])
        gains = np.array([0, 0, 1, 3])
        ideal = sorted((gains[v] for v in labels.values()), reverse=True)[:10]
        dcg = gains[y[:10]] @ discount
        idcg = np.dot(ideal, discount[:len(ideal)])
        rows.append([np.sum(y == 3) / max(1, sum(j == 3 for j in labels.values())),
                     np.sum(y == 2) / max(1, sum(j == 2 for j in labels.values())),
                     dcg / idcg if idcg else 0., np.sum([labels.get(j, -1) == 0 for j in r])])
    return np.array(rows)


def fit_catalog(o, cfg):
    q, d, _, truth, _, _ = data(o.cache)
    if o.model == "e5":
        emb = wands_embeddings(o.cache, q, d, o.threads)[1]
    else:
        order = sorted(range(len(d)), key=lambda i: (len(d[i]), i))
        ordered = np.concatenate([
            encode(o.cache, o.model, cfg, [d[i] for i in order[k:k + 2048]], False, 64, o.threads, 64,
                   "wands-locality-crossover") for k in range(0, len(d), 2048)])
        emb = np.empty_like(ordered)
        emb[order] = ordered
    return q, emb, truth


def graded_retrieval(ranks, truth, indices):
    discount=1/np.log2(np.arange(2,502))
    gain={3:3.,2:1.}
    vals=[]
    for row,idx in zip(ranks,indices):
        grades=truth[idx]
        observed=np.asarray([gain.get(grades.get(int(item)),0.) for item in row])
        ideal=np.asarray(sorted((gain.get(y,0.) for y in grades.values()),reverse=True)[:500])
        vals.append(float(observed@discount[:len(observed)])/max(1.,float(ideal@discount[:len(ideal)])))
    return np.asarray(vals)


def esci_catalog(o, cfg, *, return_catalog=False):
    sampled=sample(o.cache,o.esci_fit,o.esci_val,o.esci_test,test_offset=o.esci_offset,
                   return_ids=return_catalog)
    parts, docs, _ = sampled[:3]
    q, truth = [], []
    groups = {}
    for name in ("fit", "val", "test"):
        part = parts[name]
        groups[name] = np.arange(len(q), len(q) + len(part["titles"]))
        q.extend(part["titles"])
        truth.extend({int(j): int(v) for j, v in zip(ids, y) if v >= 0}
                     for ids, y in zip(part["idx"], part["labels"]))
    perm = sorted(range(len(docs)), key=lambda i: (len(docs[i]), i))
    blocks = [encode(o.cache, o.model, cfg, [docs[i] for i in perm[k:k + 1536]], False, 48,
                     o.threads, 128, "esci-quantized-weight-edit")
              for k in range(0, len(docs), 1536)]
    ordered = np.concatenate(blocks)
    matrix = np.empty_like(ordered)
    matrix[perm] = ordered
    result=(q,matrix,truth,groups)
    return (*result,docs,sampled[3]) if return_catalog else result


def run(o):
    if o.dataset != "esci" and o.model == "minilm":
        raise ValueError("MiniLM is configured for ESCI only")
    cfg = json.loads(Path("models.json").read_text())[o.model]
    if o.dataset == "esci":
        q, docs, truth, groups = esci_catalog(o, cfg)
    else:
        q, docs, truth = fit_catalog(o, cfg)
        groups = None
    levels = 2**(o.bits - 1) - 1
    quant_docs = unit(round_rows(docs, levels))
    f = o.cache / "models" / (o.model + "-" + cfg["revision"][:8])
    ckpt, tokenizer = f / "model.onnx", f / "tokenizer.json"
    graph, _, (gamma, beta) = model_info(ckpt,allow_zero=True)
    gamma_name,beta_name=layer_norm_parameters(graph)
    del graph
    traced=bool(np.any(np.abs(gamma)<=1e-6))
    if traced:
        raw,h=forward_raw(ckpt,tokenizer,cfg,q,o.threads,return_normalized=True)
        np.testing.assert_allclose(raw,h*gamma+beta,atol=2e-5,rtol=0)
    else:
        raw = forward_raw(ckpt, tokenizer, cfg, q, o.threads)
        h = (raw - beta) / gamma
    if groups is not None:
        fit, valid, test = (groups[k] for k in ("fit", "val", "test"))
    else:
        split = sorted((i for i, s in enumerate(q) if not held_out(s)),
                       key=lambda i: hashlib.sha256(("wands-qat:" + normalized_query(q[i])).encode()).digest())
        valid, fit = np.array(split[:32]), np.array(split[32:])
        test = np.array([i for i, s in enumerate(q) if held_out(s)])
    guidance=None
    if o.teacher_head_audit is not None:
        guidance=json.loads(o.teacher_head_audit.read_text())
        if (o.dataset!="esci" or guidance["retriever"]!=o.model or guidance["index_bits"]!=o.bits or guidance["fit_queries"]!=len(fit)):
            raise ValueError("Teacher fit evidence must match this benchmark split")
    idx, short, y, m, protect, cut, pair = pack(raw, quant_docs, truth, fit, levels,
                                               graded_pairs=o.objective=="pairwise-graded",
                                               teacher_cases=None if guidance is None else guidance["cases"],protect_teacher_head=o.protect_teacher_head,
                                               teacher_mix_weight=o.teacher_mix_weight)
    baseline_validation_ranks=score_ranks(raw[valid],quant_docs,levels,500)
    validation_base = measure(baseline_validation_ranks, truth, valid).mean(0)
    trials=o.scale_trials or (1.,)
    if o.validation_target=="graded500":
        baseline_graded=graded_retrieval(baseline_validation_ranks,truth,valid).mean()
    guard_idx=np.setdiff1d(fit,idx)
    if o.support_priority=="activation-contrast" and (not o.sparse_support or not len(guard_idx)):
        raise ValueError("Activation-contrast support requires sparse budgets and non-training fit query controls")
    test_queries = [q[i] for i in test]
    raw_test = forward_raw(ckpt, tokenizer, cfg, test_queries, o.threads)
    base_ranks = score_ranks(raw_test, quant_docs, levels, 500)
    test_base = measure(base_ranks, truth, test)
    out = {"model": o.model, "bits": o.bits, "fit_queries_with_training_lists": len(idx), "validation_queries": len(valid),
           "test_queries": len(test), "metrics": ["Exact recall@500", "Partial recall@500", "Judged nDCG@10", "Mean Irrelevant in top500"],
           "float_and_quant_fit": {}, "baseline_metrics": test_base.mean(0).tolist()}
    if groups is not None:
        out["dataset"] = "sampled ESCI"
        if (o.esci_fit, o.esci_val, o.esci_test, o.esci_offset) != (192, 64, 192, 6000):
            out["requested_esci_split"] = {"fit": o.esci_fit, "val": o.esci_val, "test": o.esci_test, "test_offset": o.esci_offset}
        out["catalog_size"] = len(docs)
        out["metrics"][1] = "Substitute recall@500"
        out["graded_ndcg_gains"] = {"Exact": 3, "Substitute": 1, "Complement": 0, "Irrelevant": 0}
    if traced:
        out["layernorm_inputs_traced_directly"]=True
        out["near_zero_baseline_scale_coordinates"]=int(np.count_nonzero(np.abs(gamma)<=1e-6))
    if o.sparse_support:
        out["sparse_support_menu"] = o.sparse_support
    if o.objective != "listwise":
        out["objective"] = o.objective
        out["fit_queries_with_cross_boundary_pairs"] = int(np.count_nonzero(np.any(pair, axis=(1, 2))))
    if o.partial_guard:
        out["partial_guard_strength"] = o.partial_guard
        out["fit_protected_partial_pairs"] = int(protect.sum())
    if guidance is not None:
        out["fit_head_teacher"]={"source":o.teacher_head_audit.name,"fit_targets_with_known_exact_gain":guidance["counts"]["known_exact_gain"],
                                 "batch_policy":guidance["cross_encoder_batching"]}
        if o.protect_teacher_head:
            out["fit_exact_head_guard"]=guidance["head_protection"]
        if o.teacher_mix_weight:
            out["fit_head_teacher"]["head_positive_pair_multiplier"]=1+o.teacher_mix_weight
            out["fit_head_teacher"]["total_pair_weight"]="Preserved relative to ordinary fit after upweighting useful misses."
    if o.validation_target!="exact":
        out["validation_target"]=o.validation_target
    if o.validation_max_churn is not None:
        out["validation_max_churn"]=o.validation_max_churn
    if o.scale_trials:
        out["locked_update_multipliers"]=o.scale_trials
    if o.support_priority!="activation-magnitude":
        out["support_priority"]=o.support_priority
        out["support_contrast_fit_controls"]=len(guard_idx)
    family=getattr(o,"parameter_family","both")
    family_mask=None
    if family!="both":
        family_mask=np.zeros((2,len(gamma)),dtype=bool)
        family_mask[0 if family=="scale" else 1]=True
        if o.sparse_support and max(o.sparse_support)>int(family_mask.sum()):
            raise ValueError("Sparse budget exceeds the selected parameter family")
        out["parameter_family"]=family
    for name, mode in [("float_query_training", None), ("quantized_query_training", levels)]:
        variants = [{"l2": 0., "validation_deltas": [0., 0., 0., 0.], "delta": np.zeros((2, len(gamma)))}]
        if o.validation_max_churn is not None:
            variants[0]["validation_churn"]=0.
        if o.validation_target=="graded500":
            variants[0]["validation_graded500_delta"]=0.
        def append(trained, r, support=None):
            for steps, original in trained.items():
                for scale in trials:
                    edit=original if scale==1. else original*scale
                    current = raw[valid] + h[valid] * edit[0] + edit[1]
                    rank1=score_ranks(current,quant_docs,levels,500)
                    v = measure(rank1, truth, valid).mean(0) - validation_base
                    variant = {"l2": float(np.linalg.norm(edit)), "validation_deltas": v.tolist(), "delta": edit,
                               "regularization": r, "steps": steps}
                    if support is not None:
                        variant["support"] = support
                    if o.scale_trials:
                        variant["update_multiplier"]=scale
                    if o.validation_target=="graded500":
                        variant["validation_graded500_delta"]=float(graded_retrieval(rank1,truth,valid).mean()-baseline_graded)
                    if o.validation_max_churn is not None:
                        variant["validation_churn"]=sum(set(x)!=set(y) for x,y in zip(baseline_validation_ranks,rank1))/len(valid)
                    variants.append(variant)

        for r in (.05, .5):
            history = train(raw[idx], h[idx], short, y, m, mode, levels, r, (60, 120), protect, cut, o.partial_guard, pair, o.objective, family_mask)
            if not o.sparse_support:
                append(history, r)
                continue
            fit_rms=np.sqrt(np.mean(h[idx]**2,axis=0))
            if o.support_priority=="activation-contrast":
                guard_rms=np.sqrt(np.mean(h[guard_idx]**2,axis=0))
                fit_rms=fit_rms * (fit_rms+.05)/(guard_rms+.05)
            factors = np.stack((fit_rms, np.ones(len(gamma))))
            importance = np.abs(history[120] * factors).ravel()
            if family_mask is not None:
                importance[~family_mask.ravel()]=-np.inf
            coordinates = np.argsort(-importance, kind="stable")
            for count in o.sparse_support:
                support = np.zeros(importance.shape, dtype=bool)
                support[coordinates[:count]] = True
                mt = train(raw[idx], h[idx], short, y, m, mode, levels, r, (60, 120), protect, cut,
                           o.partial_guard, pair, o.objective, support.reshape(history[120].shape))
                append(mt, r, count)
        eligible = [z for z in variants if z["validation_deltas"][1] >= -.0025 and z["validation_deltas"][2] >= -.0025
                    and (o.validation_max_churn is None or z["validation_churn"]<=o.validation_max_churn)]
        if o.validation_target=="graded500":
            eligible=[z for z in eligible if z["validation_deltas"][0]>=-.0025]
            pick=max(eligible,key=lambda z:(z["validation_graded500_delta"],-z["l2"]))
        else:
            pick = max(eligible, key=lambda z: (z["validation_deltas"][0], -z["l2"]))
        delta = pick["delta"]
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            path = Path(tmp) / "patched.onnx"
            count = materialize(ckpt, path, gamma + delta[0], beta + delta[1])
            edited = forward_raw(path, tokenizer, cfg, test_queries, o.threads)
        r = score_ranks(edited, quant_docs, levels, 500)
        physical = measure(r, truth, test)
        differences = physical - test_base
        rng = np.random.default_rng(229)
        boot = differences[rng.integers(len(test), size=(1000, len(test)))].mean(1)
        serial = lambda z: {k: v for k, v in z.items() if k != "delta"}
        result = {"chosen": serial(pick), "validation_trials": [serial(z) for z in variants], "changed_weights": count,
                  "test_metrics": physical.mean(0).tolist(), "test_deltas": differences.mean(0).tolist(),
                  "paired_bootstrap_interval": np.quantile(boot, [.025, .975], axis=0).tolist(),
                  "test_top500_sets_changed": sum(set(a) != set(b) for a, b in zip(base_ranks, r))}
        if o.validation_target=="graded500":
            checked=graded_retrieval(r,truth,test)
            baseline=graded_retrieval(base_ranks,truth,test)
            effect=checked-baseline
            resampled=effect[np.random.default_rng(229).integers(0,len(effect),size=(1000,len(effect)))].mean(1)
            result["test_graded500"]={"baseline":float(baseline.mean()),"edited":float(checked.mean()),
                                     "delta":float(effect.mean()),"paired_bootstrap_interval":np.quantile(resampled,[.025,.975]).tolist()}
        if o.sparse_support:
            stored = []
            for tensor_name, v, update in ((gamma_name, gamma, delta[0]), (beta_name, beta, delta[1])):
                physical_delta = (v + update).astype(v.dtype) - v
                stored.extend({"tensor": tensor_name,
                               "coordinate": int(j), "stored_delta": float(physical_delta[j])}
                              for j in np.flatnonzero(physical_delta))
            assert len(stored) == count
            result["stored_edits"] = stored
        out["float_and_quant_fit"][name] = result
        print(name, json.dumps(result), flush=True)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--model", choices=["bge", "e5", "minilm"], required=True)
    p.add_argument("--dataset", choices=["wands", "esci"], default="wands")
    p.add_argument("--esci-fit", type=int, default=192)
    p.add_argument("--esci-val", type=int, default=64)
    p.add_argument("--esci-test", type=int, default=192)
    p.add_argument("--esci-offset", type=int, default=6000)
    p.add_argument("--bits", type=int, choices=[6, 8, 10], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--partial-guard", type=float, default=0.)
    p.add_argument("--objective", choices=["listwise", "pairwise", "pairwise-graded"], default="listwise")
    p.add_argument("--sparse-support", type=int, nargs="+", default=[])
    p.add_argument("--parameter-family",choices=("both","scale","bias"),default="both",help="Restrict both support discovery and refitting to the chosen LayerNorm tensor.")
    p.add_argument("--validation-max-churn",type=float,help="Reject trial patches moving more than this fraction of validation top-500 sets.")
    p.add_argument("--validation-target",choices=("exact","graded500"),default="exact",
                   help="Choose using validation Exact recall@500, or judged nDCG@500 with the same nearby metric safeguards.")
    p.add_argument("--scale-trials",type=float,nargs="+",help="Check multipliers of fitted parameter updates on validation only.")
    p.add_argument("--teacher-head-audit",type=Path,help="Keep only fit misses that gained a known Exact slot on a shared fitter reranker replay.")
    p.add_argument("--protect-teacher-head",action="store_true",help="Include the fit set's current known Exact head items in the cutoff retention penalty.")
    p.add_argument("--teacher-mix-weight",type=float,default=0.,help="Keep the broad pair set and add this weight multiplier to head-improving fit positives.")
    p.add_argument("--support-priority",choices=("activation-magnitude","activation-contrast"),default="activation-magnitude",
                   help="Activation contrast rewards scale coordinates activated more on boundary fit examples than on the other fit queries.")
    o=p.parse_args()
    if o.protect_teacher_head and (not o.teacher_head_audit or not o.partial_guard):
        p.error("--protect-teacher-head requires a head audit plus a nonzero cutoff-guard weight")
    if o.teacher_mix_weight<0 or (o.teacher_mix_weight and (not o.teacher_head_audit or o.objective=="listwise")):
        p.error("--teacher-mix-weight requires positive weight, pairwise loss and a head audit")
    run(o)
