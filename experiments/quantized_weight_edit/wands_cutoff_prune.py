"""Select smaller physical subsets of the locked WANDS BGE patch before test."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize, replay_fresh_heads
from fit_expanded_cutoff_lp import all_targets
from fit_refreshed_margin_lp import cutoff_negatives, linearize, pack


def orders(stored, indices, repairs, guards):
    """Three fit-only support orders; signed usefulness is not absolute magnitude."""
    d=stored[indices]
    contribution=(repairs[:,indices]*d).mean(0)
    risk=np.sqrt(np.mean((guards[:,indices]*d)**2,axis=0))
    scores={"absolute_stored_delta":np.abs(d),"fit_repair_contribution":contribution,
            "fit_contribution_per_guard_drift":contribution/np.maximum(risk,1e-8)}
    return {k:indices[np.argsort(-v,kind="stable")].tolist() for k,v in scores.items()}


def replay_pruned(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    full=json.loads(o.fit_report.read_text())
    p=json.loads(o.prune_report.read_text())
    if (full["model"],full["model_revision"],full["catalog_size"])!=(o.model,cfg["revision"],len(docs)):
        raise ValueError("Full patch does not match the pinned WANDS index")
    if (p["model"],p["locked_fit_report"])!=(o.model,o.fit_report.name):
        raise ValueError("Pruned patch differs from full source")
    base=qat.score_ranks(forward_raw(ckpt,tok,cfg,q["test"],o.threads),docs,127,500)
    states={"identity":base}
    arms={"full":full["methods"]["admit"]["stored_edits"],
          **{k:m["stored_edits"] for k,m in p["methods"].items()}}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        file=Path(td)/"checkpoint.onnx"
        by_patch={():base}
        for k,edits in arms.items():
            key=tuple((e["coordinate"],e["stored_delta"]) for e in edits)
            if key not in by_patch:
                vector=gamma.copy()
                for e in edits:
                    if e["tensor"]!=tensor:
                        raise ValueError("Expected only physical scale edits")
                    vector[e["coordinate"]]+=np.float32(e["stored_delta"])
                assert materialize(ckpt,file,vector,beta)==len(edits)
                by_patch[key]=qat.score_ranks(forward_raw(file,tok,cfg,q["test"],o.threads),docs,127,500)
            states[k]=by_patch[key]
    computed=candidate_report(qat,states,y["test"],range(len(q["test"])))
    computed["metrics"][1]="Partial recall@500"
    if computed!=p["held_out"]:
        raise ValueError("Physical candidate replay did not reproduce the pruned report")
    p["locked_prune_report"]=o.prune_report.name
    p["held_out_heads"]=replay_fresh_heads(o.cache,o.threads,states,q["test"],titles,y["test"],
                                          o.head_progress,"wands_pruned",True)
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(p,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


def run(o):
    qat,cfg,docs,q,_,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    fit=json.loads(o.fit_report.read_text())
    if (fit["model"],fit["model_revision"],fit["catalog_size"])!=(o.model,cfg["revision"],len(docs)):
        raise ValueError("Expected the exact locked WANDS fit")
    baseline={k:forward_raw(ckpt,tok,cfg,q[k],o.threads) for k in q}
    trace={k:forward_raw(ckpt,tok,cfg,q[k],o.threads,return_normalized=True)[1] for k in ("val","fit")}
    source=gamma.copy()
    for e in fit["methods"]["admit"]["stored_edits"]:
        if e["tensor"]!=tensor:
            raise ValueError("Expected a physical scale edit")
        source[e["coordinate"]]+=np.float32(e["stored_delta"])
    d=source-gamma
    changed=np.flatnonzero(d)
    if not len(changed):
        raise ValueError("No edits to prune")
    rank=qat.score_ranks(baseline["fit"],docs,127,1000)
    positive=all_targets(rank,y["fit"])
    pairs=pack(positive,cutoff_negatives(rank,positive))
    _,gr=linearize(qat,baseline["fit"],trace["fit"],docs,127,pairs)
    guard=[]
    for i,r in enumerate(rank):
        keep=[j for j in r[449:500] if y["fit"][i].get(j) in (2,3)]
        if keep:
            guard.append((i,keep,r[500]))
    mg,gg=linearize(qat,baseline["fit"],trace["fit"],docs,127,guard)
    gg=gg[mg>0]
    orders_by_selector=orders(d,changed,gr,gg)
    opts=sorted({min(k,len(changed)) for k in (1,2,4,8,12,16,24,32,40,len(changed))})
    reference={k:qat.score_ranks(baseline[k],docs,127,500) for k in ("val","test")}
    ids=range(len(q["val"]))
    bv=qat.measure(reference["val"],y["val"],ids).mean(0)
    def validation(r):
        z=(qat.measure(r,y["val"],ids).mean(0)-bv).tolist()
        moves=sum(500-len(set(a)&set(b)) for a,b in zip(r,reference["val"]))
        return {"delta":z,"candidate_replacements":moves}
    def eligible(v):
        a,b,c,e=v["delta"]
        return a>0 and b>=-.0025 and c>=-.0025 and e<=0.
    def priority(row):
        v=row.get("physical_validation",row)
        return (v["delta"][0],-v["candidate_replacements"],-row["retained_count"])
    abstain={"retained_count":0,**validation(reference["val"])}
    tests={"identity":reference["test"]}
    report={"scope":"No refitting. Order exact stored signs and values by magnitude, mean fitted repair contribution, or signed fit contribution divided by RMS protected margin drift. Select nested supports only on validation with fixed grade guards, then physically replay held-out queries.",
            "model":o.model,"locked_fit_report":o.fit_report.name,"catalog_size":len(docs),
            "query_counts":{k:len(v) for k,v in q.items()},"fit_repair_pairs":len(gr),"fit_guards":len(gg),
            "stored_original_weights":len(changed),"methods":{}}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"patched.onnx"
        assert materialize(ckpt,fn,source,beta)==len(changed)
        tests["full"]=qat.score_ranks(forward_raw(fn,tok,cfg,q["test"],o.threads),docs,127,500)
        for mode,order in orders_by_selector.items():
            trials=[]
            for width in opts:
                v=np.zeros_like(d)
                keep=order[:width]
                v[keep]=d[keep]
                r=qat.score_ranks(baseline["val"]+trace["val"]*v,docs,127,500)
                trials.append(({"retained_count":width,**validation(r)},v))
            selected,current=abstain,np.zeros_like(d)
            checked=[]
            for row,v in sorted((a for a in trials if eligible(a[0])),key=lambda a:priority(a[0]),reverse=True)[:3]:
                edited=(gamma+v).astype(gamma.dtype)
                assert materialize(ckpt,fn,edited,beta)==row["retained_count"]
                vals=validation(qat.score_ranks(forward_raw(fn,tok,cfg,q["val"],o.threads),docs,127,500))
                result={**row,"physical_validation":vals}
                checked.append(result)
                if eligible(vals) and priority(result)>priority(selected):
                    selected,current=result,v
            coords=np.flatnonzero(current)
            if len(coords):
                assert materialize(ckpt,fn,(gamma+current).astype(gamma.dtype),beta)==len(coords)
                tests[mode]=qat.score_ranks(forward_raw(fn,tok,cfg,q["test"],o.threads),docs,127,500)
            else:
                tests[mode]=reference["test"]
            report["methods"][mode]={"chosen":selected,"support_order":order,
                                     "validation_trials":[abstain,*[t for t,_ in trials]],
                                     "physical_validation_trials":checked,
                                     "stored_edits":[{"tensor":tensor,"coordinate":int(j),"stored_delta":float(current[j])} for j in coords]}
            print(mode,selected,flush=True)
    out=candidate_report(qat,tests,y["test"],range(len(q["test"])))
    out["metrics"][1]="Partial recall@500"
    if out["by_arm"]["full"]!=fit["held_out"]["by_arm"]["admit"]:
        raise ValueError("Locked full patch did not repeat exactly")
    report["held_out"]=out
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--fit-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--prune-report",type=Path)
    p.add_argument("--head-progress",type=Path)
    p.add_argument("--out",type=Path,required=True)
    o=p.parse_args()
    replay_pruned(o) if o.prune_report else run(o)
