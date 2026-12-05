"""Isolate fit-target supply for grade-free rank-500 sparse scale repair."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from fit_boundary_margin_lp import (
    candidate_report, fit_step, forward_raw, materialize, prepare,
)
from fit_refreshed_margin_lp import cutoff_negatives, linearize, pack, targets
from count_crossing_milp import fit_crossings


def all_targets(ranks, truth):
    """Only a known Exact is a supervised target; no judgment required for cutoff rivals."""
    picked = {i:[int(j) for j in row[500:1000] if truth[i].get(j) == 3][:3]
              for i,row in enumerate(ranks)}
    return {i:hits for i,hits in picked.items() if hits}


def blocked_ranks(qat, raw, docs, levels, k):
    return np.concatenate([qat.score_ranks(raw[i:i+256],docs,levels,k)
                           for i in range(0,len(raw),256)],axis=0)


def run(o):
    qat,docs,levels,q,y,ckpt,tok,cfg,gamma,beta,tensor,raw,hidden,errors,added=prepare(o)
    if len(q["extra_fit"])!=o.extra_fit:
        raise ValueError("Expected enough disjoint public training queries")
    baseline=qat.score_ranks(raw["fit"],docs,levels,1000)
    more=blocked_ranks(qat,raw["extra_fit"],docs,levels,1000)
    judged,neg=targets(baseline,y["fit"])
    plain=all_targets(baseline,y["fit"])
    additional=all_targets(more,y["extra_fit"])
    n=len(baseline)
    combined=np.vstack([baseline,more])
    old_guard=[]
    for i,row in enumerate(baseline):
        protect=[j for j in row[449:500] if y["fit"][i].get(j) in (2,3)]
        if protect:
            old_guard.append((i,protect,row[500]))
    gm,gj=linearize(qat,raw["fit"],hidden["fit"],docs,levels,old_guard)
    gj,gm=gj[gm>0],gm[gm>0]
    _,g=linearize(qat,raw["fit"],hidden["fit"],docs,levels,pack(judged,neg))
    support=np.argsort(-np.abs(g.mean(0)),kind="stable")
    x=np.vstack([raw["fit"],raw["extra_fit"]])
    h=np.vstack([hidden["fit"],hidden["extra_fit"]])
    base={k:qat.score_ranks(raw[k],docs,levels,500) for k in ("val","original","fresh")}
    vi=range(len(q["val"]))
    bv=qat.measure(base["val"],y["val"],vi).mean(0)
    arms={k:{"identity":base[k]} for k in ("original","fresh")}
    result={"scope":"Static actual rank-500 competitor and identical frozen support ordering, guard margins, budget grid and physical validation; only the supervised Exact miss bank changes.",
            "catalog_size":len(docs),"fresh_only_titles":added,"tensor":tensor,
            "original_fit_queries":n,"additional_fit_queries":len(more),"validation_queries":len(vi),
            "fit_protected_margins":len(gm),"original_support_coordinates":support[:64].tolist(),
            "trace_to_uninstrumented_max_abs_errors":errors,
            "extra_fit_indexed_exact":sum(sum(g==3 for g in row.values()) for row in y["extra_fit"]),
            "extra_fit_indexed_weak":sum(sum(g in (0,1) for g in row.values()) for row in y["extra_fit"]),
            "methods":{},"held_out":{}}

    def stats(ranks):
        delta=qat.measure(ranks,y["val"],vi).mean(0)-bv
        count=sum(500-len(set(a)&set(b)) for a,b in zip(ranks,base["val"]))
        return {"delta":delta.tolist(),"candidate_replacements":count}

    def eligible(record):
        a,b,c,d=record["delta"]
        return a>0 and b>=-.0025 and c>=-.0025 and d<=0

    banks={
        "judged_eligibility":judged,"any_exact_original":plain,
        "plus_half":{**plain,**{n+i:p for i,p in additional.items() if i<len(more)//2}},
        "plus_all":{**plain,**{n+i:p for i,p in additional.items()}},
    }
    if o.count_crossings:
        banks["count_crossings_full"]=banks["plus_all"]
        result["scope"] += " A mixed-integer full-bank arm maximizes the number of predicted cutoff crossings, not mean hinge slack."
    if o.near_zero_crossing:
        banks["hinge_near_zero"]=banks["plus_all"]
        banks["count_near_zero"]=banks["plus_all"]
        result["scope"] += " Repeat both full-bank objectives at the near-zero score margin of 0.000001 with the same budgets and guards."
    for label,positives in banks.items():
        goal=1e-6 if label.endswith("near_zero") else .001
        print(label,len(positives),sum(map(len,positives.values())),flush=True)
        comp=cutoff_negatives(combined,positives)
        rm,rj=linearize(qat,x,h,docs,levels,pack(positives,comp))
        identity={"support":0,"l1_budget":0.,**stats(base["val"])}
        trials=[(identity,np.zeros_like(gamma))]
        for dim in (16,32,64):
            for budget in (.08,.24,.48):
                diag={}
                if label.startswith("count_"):
                    change,diag=fit_crossings(rm,rj,gm,gj,support[:dim],budget,reserve=goal)
                else:
                    change=fit_step(rm,rj,gm,gj,support[:dim],budget,.75,goal=goal)
                    if o.count_crossings or o.near_zero_crossing:
                        diag["solver_crossings"]=int(np.sum(rm+rj@change>=goal-2e-7))
                sim=qat.score_ranks(raw["val"]+hidden["val"]*change,docs,levels,500)
                trials.append(({"support":dim,"l1_budget":budget,"nonzero_proposal":int(np.count_nonzero(change)),**stats(sim),**diag},change))
        shortlist=sorted((t for t in trials if eligible(t[0])),
                         key=lambda t:(-t[0]["delta"][0],t[0]["candidate_replacements"],t[0]["nonzero_proposal"]))
        audits=[]
        seen=set()
        best,change=trials[0]
        with tempfile.TemporaryDirectory(dir=o.cache) as folder:
            dest=Path(folder)/"edit.onnx"
            for trial,d in shortlist:
                actual=(gamma+d).astype(gamma.dtype)
                if actual.tobytes() in seen:
                    continue
                seen.add(actual.tobytes())
                assert materialize(ckpt,dest,actual,beta)==np.count_nonzero(actual!=gamma)
                checked=stats(qat.score_ranks(forward_raw(dest,tok,cfg,q["val"],o.threads),docs,levels,500))
                row={**trial,"physical_validation":checked}
                audits.append(row)
                current=best.get("physical_validation",best)
                if eligible(checked) and (checked["delta"][0],-checked["candidate_replacements"])>(current["delta"][0],-current["candidate_replacements"]):
                    best,change=row,d
                if len(audits)==3:
                    break
            actual=(gamma+change).astype(gamma.dtype)
            edited=np.flatnonzero(actual!=gamma)
            if len(edited):
                assert materialize(ckpt,dest,actual,beta)==len(edited)
            for cohort,m in arms.items():
                m[label]=qat.score_ranks(forward_raw(dest,tok,cfg,q[cohort],o.threads),docs,levels,500) if len(edited) else base[cohort]
        result["methods"][label]={"fit_queries_with_pair":len(positives),"fit_pairs":len(rm),
            "chosen":best,"validation_trials":[t for t,_ in trials],"physical_validation_trials":audits,
            "predicted_fit_guard_floor_violations":int(np.sum(gj@(actual-gamma)<-.25*gm-1e-7)),
            "stored_edits":[{"tensor":tensor,"coordinate":int(j),"stored_delta":float(actual[j]-gamma[j])} for j in edited]}
        print(label,best,flush=True)
    for k,m in arms.items():
        result["held_out"][k]={"queries":len(q[k]),"metrics":candidate_report(qat,m,y[k],range(len(q[k])))}
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--fresh-offset",type=int,default=5500)
    p.add_argument("--fresh-queries",type=int,default=96)
    p.add_argument("--extra-fit",type=int,default=4096)
    p.add_argument("--count-crossings",action="store_true",help="Add a time-bounded mixed-integer full-bank arm")
    p.add_argument("--near-zero-crossing",action="store_true",help="Add matched near-zero margin hinge and count arms")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
