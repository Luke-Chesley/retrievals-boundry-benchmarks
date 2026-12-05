"""Distinguish cross-locale cutoff gradient disagreement from within-locale fit noise."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import CFG, ENCODER_SHA, MODEL, catalogue, check_asset, forward_raw, qat


def unit(x):
    return x/max(float(np.linalg.norm(x)),1e-12)


def quantiles(x):
    return np.quantile(x,[.025,.25,.5,.75,.975]).tolist()


def gradient_audit(rows, seed=604, draws=1000):
    """Block by query; a query contributes one average gradient rather than one per positive."""
    rng=np.random.default_rng(seed)
    x,y=(rows[k] for k in ("es","jp"))
    half=min(len(x),len(y))//2
    if half==0:
        raise ValueError("Need at least two queries per locale")
    samples={k:[] for k in ("within_es","within_jp","cross_locale","cross_coordinate_shuffle")}
    for _ in range(draws):
        u,v=(rng.permutation(len(a))[:2*half] for a in (x,y))
        l0,l1=(unit(x[indices].mean(0)) for indices in (u[:half],u[half:]))
        r0,r1=(unit(y[indices].mean(0)) for indices in (v[:half],v[half:]))
        samples["within_es"].append(l0@l1)
        samples["within_jp"].append(r0@r1)
        samples["cross_locale"].append(l0@r0)
        samples["cross_coordinate_shuffle"].append(l0@rng.permutation(r0))
    means=[unit(a.mean(0)) for a in (x,y)]
    return {"draws":draws,"seed":seed,"equal_queries_per_half":half,
            "queries_by_locale":{k:len(a) for k,a in rows.items()},
            "full_equal_query_cosine":float(means[0]@means[1]),
            "descriptive_quantile_order":[.025,.25,.5,.75,.975],
            "by_arm":{k:quantiles(x) for k,x in samples.items()}}


def run(o):
    from fit_expanded_cutoff_lp import all_targets
    from fit_refreshed_margin_lp import cutoff_negatives, linearize, pack
    source=json.loads(o.previous.read_text())
    if source["model"]!=CFG["id"] or source["revision"]!=CFG["revision"]:
        raise ValueError("Different model than the prior matched benchmark")
    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=root/"model.onnx",root/"tokenizer.json"
    for f,sha in zip((ckpt,tok),ENCODER_SHA):
        check_asset(f,sha)
    rows={}
    fit_details={}
    for locale in ("es","jp"):
        q,docs,truth,_,_=catalogue(o,locale)
        raw,hidden=forward_raw(ckpt,tok,CFG,q["fit"],o.threads,return_normalized=True)
        ranks=qat.score_ranks(raw,docs,127,1000)
        targets=all_targets(ranks,truth["fit"])
        pairs=pack(targets,cutoff_negatives(ranks,targets))
        margins,all_gradients=linearize(qat,raw,hidden,docs,127,pairs)
        steps=np.cumsum([len(pos) for _,pos,_ in pairs])
        rows[locale]=np.vstack([a.mean(0) for a in np.split(all_gradients,steps[:-1])])
        src=source["fit"][locale]
        if len(margins)!=src["fit_pairs"] or len(rows[locale])!=src["fit_queries_with_pairs"]:
            raise ValueError("Replayed fit queries differ from the fixed benchmark")
        fit_details[locale]={"pairs":len(margins),"queries":len(rows[locale])}
        print(locale,len(margins),len(rows[locale]),flush=True)
    result={"scope":"Use fit data only. Recompute exact benchmark cutoff-pair derivatives. Average multiple positive gradients within each query; give each query equal weight. Compare equal-size random query-group halves within and across locales, plus a coordinate-shuffled cross-locale null. Quantiles describe variability under repeated overlapping splits, not independent confidence intervals or a causal test of language.",
            "benchmark":o.previous.name,"model":CFG["id"],"revision":CFG["revision"],"fit":fit_details,
            **gradient_audit(rows,draws=o.draws)}
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--draws",type=int,default=1000)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
