"""Independent-catalog physical cutoff LPs: admissions versus joint candidate churn."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from fit_boundary_margin_lp import LAB, candidate_report, fit_step
from fit_expanded_cutoff_lp import all_targets
from fit_refreshed_margin_lp import cutoff_negatives, linearize, pack
from esci_matched_catalog import replay_fresh_heads
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info
from wands_transfer import data, held_out, normalized_query


def boundary_removals(ranks, truth):
    out=[]
    for i,r in enumerate(ranks):
        weak=[int(j) for j in r[449:500] if truth[i].get(int(j))==0]
        if weak:
            out.append((i,[int(r[500])]*len(weak),weak))
    return out


def blocks(o):
    spec=importlib.util.spec_from_file_location("qat",LAB/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    cfg=json.loads(Path("models.json").read_text())[o.model]
    queries,titles,_,labels,_,_=data(o.cache)
    _,vec,_=qat.fit_catalog(o,cfg)
    docs=qat.unit(qat.round_rows(vec,127))
    del vec
    order=sorted((i for i,q in enumerate(queries) if not held_out(q)),
                 key=lambda i:hashlib.sha256(("wands-qat:"+normalized_query(queries[i])).encode()).digest())
    parts={"fit":order[32:],"val":order[:32],"test":[i for i,q in enumerate(queries) if held_out(q)]}
    q={k:[queries[i] for i in v] for k,v in parts.items()}
    truth={k:[labels[i] for i in v] for k,v in parts.items()}
    folder=o.cache/"models"/(o.model+"-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    mdl,_,(gamma,beta)=model_info(ckpt,allow_zero=True)
    tensor,_=layer_norm_parameters(mdl)
    del mdl
    return qat,cfg,docs,q,titles,truth,ckpt,tok,gamma,beta,tensor


def replay_locked(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    report=json.loads(o.locked_report.read_text())
    if (report["model"],report["model_revision"],report["catalog_size"])!=(o.model,cfg["revision"],len(titles)):
        raise ValueError("Locked WANDS fit used different retrieval inputs")
    raw=forward_raw(ckpt,tok,cfg,q["test"],o.threads)
    baseline=qat.score_ranks(raw,docs,127,500)
    states={"identity":baseline}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"model.onnx"
        for name,arm in report["methods"].items():
            edits=arm["stored_edits"]
            if not edits:
                states[name]=baseline
                continue
            target=gamma.copy()
            for edit in edits:
                if edit["tensor"]!=tensor:
                    raise ValueError("Expected a physical scale edit")
                target[edit["coordinate"]]+=np.float32(edit["stored_delta"])
            assert materialize(ckpt,fn,target,beta)==len(edits)
            states[name]=qat.score_ranks(forward_raw(fn,tok,cfg,q["test"],o.threads),docs,127,500)
    candidate=candidate_report(qat,states,y["test"],range(len(q["test"])))
    candidate["metrics"][1]="Partial recall@500"
    if candidate!=report["held_out"]:
        raise ValueError("Candidate replay disagrees with locked WANDS fit")
    report["locked_fit_report"]=o.locked_report.name
    report["held_out_heads"]=replay_fresh_heads(o.cache,o.threads,states,q["test"],titles,
                                               y["test"],o.head_progress,"wands_"+o.model,True)
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


def run(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    raw={k:forward_raw(ckpt,tok,cfg,q[k],o.threads) for k in q}
    replay,fit_hidden=forward_raw(ckpt,tok,cfg,q["fit"],o.threads,return_normalized=True)
    trace_error=float(np.max(np.abs(replay-raw["fit"])))
    val_trace,val_h=forward_raw(ckpt,tok,cfg,q["val"],o.threads,return_normalized=True)
    val_error=float(np.max(np.abs(val_trace-raw["val"])))
    rank=qat.score_ranks(raw["fit"],docs,127,1000)
    positive=all_targets(rank,y["fit"])
    up=pack(positive,cutoff_negatives(rank,positive))
    down=boundary_removals(rank,y["fit"])
    protected=[]
    for i,row in enumerate(rank):
        guarded=[j for j in row[449:500] if y["fit"][i].get(j) in (2,3)]
        if guarded:
            protected.append((i,guarded,row[500]))
    if not up or not down or not protected:
        raise ValueError("Not enough labeled fit pairs for the control")
    um,uj=linearize(qat,raw["fit"],fit_hidden,docs,127,up)
    dm,dj=linearize(qat,raw["fit"],fit_hidden,docs,127,down)
    gm,gj=linearize(qat,raw["fit"],fit_hidden,docs,127,protected)
    gj,gm=gj[gm>0],gm[gm>0]
    support=np.argsort(-np.abs(uj.mean(0)),kind="stable")
    base={k:qat.score_ranks(raw[k],docs,127,500) for k in ("val","test")}
    arm_rank={"identity":base["test"]}
    vi=range(len(q["val"]))
    bval=qat.measure(base["val"],y["val"],vi).mean(0)

    def measure(r):
        return {"delta":(qat.measure(r,y["val"],vi).mean(0)-bval).tolist(),
                "candidate_replacements":sum(500-len(set(a)&set(b)) for a,b in zip(r,base["val"]))}

    def eligible(t):
        a,b,c,d=t["delta"]
        return a>0 and b>=-.0025 and c>=-.0025 and d<=0

    result={"scope":"Public WANDS, stable established split. Query-encoder final scale only. One frozen 8-bit catalog; fit-only judged Exact admissions against the actual rank-500 score, optionally combine equal total mass on grade-free rank-501 vs judged Irrelevant incumbent pairs. No WANDS holdout selection.",
            "model":o.model,"model_revision":cfg["revision"],"catalog_size":len(titles),"tensor":tensor,
            "query_counts":{k:len(v) for k,v in q.items()},"admission_pairs":len(um),
            "eviction_pairs":len(dm),"positive_guard_margins":len(gm),
            "trace_to_uninstrumented_max_abs_errors":{"fit":trace_error,"val":val_error},
            "metrics":["Exact recall@500","Partial recall@500","judged nDCG@10","mean Irrelevant in top 500"],
            "methods":{}}
    eye={"support":0,"l1_budget":0.,**measure(base["val"])}
    for method in ("admit","admit_and_evict"):
        if method=="admit":
            m,g,weights=um,uj,None
        else:
            m=np.r_[um,dm]
            g=np.vstack([uj,dj])
            weights=np.r_[np.full(len(um),.5/len(um)),np.full(len(dm),.5/len(dm))]
        trials=[]
        for width in (16,32,64):
            for budget in (.08,.24,.48):
                d=fit_step(m,g,gm,gj,support[:width],budget,.75,goal=1e-6,repair_weights=weights)
                sim=qat.score_ranks(raw["val"]+val_h*d,docs,127,500)
                trials.append(({"support":width,"l1_budget":budget,
                                "stored_proposal":int(np.count_nonzero(d)),**measure(sim)},d))
        check=sorted((x for x in trials if eligible(x[0])),
                     key=lambda x:(-x[0]["delta"][0],x[0]["candidate_replacements"],x[0]["stored_proposal"]))
        best,d=eye,np.zeros_like(gamma)
        done,seen=[],set()
        with tempfile.TemporaryDirectory(dir=o.cache) as td:
            out=Path(td)/"model.onnx"
            for trial,v in check:
                a=(gamma+v).astype(gamma.dtype)
                if a.tobytes() in seen:
                    continue
                seen.add(a.tobytes())
                assert materialize(ckpt,out,a,beta)==np.count_nonzero(a!=gamma)
                checked=measure(qat.score_ranks(forward_raw(out,tok,cfg,q["val"],o.threads),docs,127,500))
                done.append({**trial,"physical_validation":checked})
                bv=best.get("physical_validation",best)
                if eligible(checked) and (checked["delta"][0],-checked["candidate_replacements"])>(bv["delta"][0],-bv["candidate_replacements"]):
                    best,d=done[-1],v
                if len(done)==3:
                    break
            stored=(gamma+d).astype(gamma.dtype)
            coords=np.flatnonzero(stored!=gamma)
            if len(coords):
                assert materialize(ckpt,out,stored,beta)==len(coords)
                arm_rank[method]=qat.score_ranks(forward_raw(out,tok,cfg,q["test"],o.threads),docs,127,500)
            else:
                arm_rank[method]=base["test"]
        result["methods"][method]={"chosen":best,"validation_trials":[eye,*[t for t,_ in trials]],
                                    "physical_validation_trials":done,
                                    "predicted_guard_floor_violations":int(np.sum(gj@(stored-gamma)<-.25*gm-1e-7)),
                                    "stored_edits":[{"tensor":tensor,"coordinate":int(j),"stored_delta":float(stored[j]-gamma[j])} for j in coords]}
        print(o.model,method,best,flush=True)
    report=candidate_report(qat,arm_rank,y["test"],range(len(q["test"])))
    report["metrics"][1]="Partial recall@500"
    result["held_out"]=report
    if o.head_progress:
        result["held_out_heads"]=replay_fresh_heads(o.cache,o.threads,arm_rank,q["test"],titles,
                                                   y["test"],o.head_progress,"wands_"+o.model,True)
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--head-progress",type=Path)
    p.add_argument("--locked-report",type=Path,help="Replay WANDS final heads with previously selected physical weights")
    p.add_argument("--out",type=Path,required=True)
    o=p.parse_args()
    replay_locked(o) if o.locked_report else run(o)
