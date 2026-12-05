"""Matched single-precision and grouped-precision physical cutoff training."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from fit_wands_cutoff_lp import blocks, forward_raw, materialize, candidate_report
from fit_boundary_margin_lp import fit_step
from fit_expanded_cutoff_lp import all_targets
from fit_refreshed_margin_lp import cutoff_negatives, linearize, pack


def robust_key(trial):
    d=list(trial["by_precision"].values())
    return (min(r["delta"][0] for r in d),sum(r["delta"][0] for r in d),
            -sum(r["candidate_replacements"] for r in d))


def acceptable(t):
    return all(d["delta"][1]>=-.0025 and d["delta"][2]>=-.0025 and d["delta"][3]<=0.
               for d in t["by_precision"].values())


def run(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    _,vectors,_=qat.fit_catalog(o,cfg)
    precision=(6,8,10)
    lev={b:(1<<(b-1))-1 for b in precision}
    indices={b:qat.unit(qat.round_rows(vectors,lev[b])) for b in precision}
    del vectors
    assert np.array_equal(indices[8],docs)
    raw={k:forward_raw(ckpt,tok,cfg,q[k],o.threads) for k in q}
    hidden={k:forward_raw(ckpt,tok,cfg,q[k],o.threads,return_normalized=True)[1] for k in ("val","fit")}
    rank={b:qat.score_ranks(raw["fit"],indices[b],lev[b],1000) for b in precision}
    # Use the same exact products across precisions, selected on the 8-bit fit bank.
    positive=all_targets(rank[8],y["fit"])
    repair={}
    guards={}
    for b in precision:
        targets=pack(positive,cutoff_negatives(rank[b],positive))
        repair[b]=linearize(qat,raw["fit"],hidden["fit"],indices[b],lev[b],targets)
        pairs=[]
        for i,row in enumerate(rank[b]):
            useful=[j for j in row[449:500] if y["fit"][i].get(j) in (2,3)]
            if useful:
                pairs.append((i,useful,row[500]))
        m,g=linearize(qat,raw["fit"],hidden["fit"],indices[b],lev[b],pairs)
        guards[b]=(m[m>0],g[m>0])
    support=np.argsort(-np.abs(repair[8][1].mean(0)),kind="stable")
    ref={b:{k:qat.score_ranks(raw[k],indices[b],lev[b],500) for k in ("val","test")} for b in precision}
    ids=range(len(q["val"]))
    def test_validation(v):
        scored={}
        for b in precision:
            r=qat.score_ranks(v,indices[b],lev[b],500)
            base=ref[b]["val"]
            scored[str(b)]={"delta":(qat.measure(r,y["val"],ids)-qat.measure(base,y["val"],ids)).mean(0).tolist(),
                            "candidate_replacements":sum(500-len(set(a)&set(c)) for a,c in zip(r,base))}
        return scored
    base_entry={"support":0,"l1_budget":0.,"by_precision":test_validation(raw["val"])}
    assert all(not v["candidate_replacements"] for v in base_entry["by_precision"].values())

    out={"scope":"Same 8-bit fit target identities across precisions, same support and trust regions, same worst-precision validation selector. The control trains on 8-bit margins and guards only, the joint arm trains on symmetric 6/8/10-bit margins and all guards.",
         "model":o.model,"catalog_size":len(titles),"query_counts":{k:len(v) for k,v in q.items()},
         "fit_targets":sum(map(len,positive.values())),"guards":{b:len(v[0]) for b,v in guards.items()},"methods":{}}
    replay={b:{"identity":ref[b]["test"]} for b in precision}
    for label,group in (("train_8",(8,)),("train_6_8_10",precision)):
        rm=np.concatenate([repair[b][0] for b in group])
        rj=np.vstack([repair[b][1] for b in group])
        gm=np.concatenate([guards[b][0] for b in group])
        gj=np.vstack([guards[b][1] for b in group])
        trials=[]
        for width in (16,32,64):
            for budget in (.08,.24,.48):
                v=fit_step(rm,rj,gm,gj,support[:width],budget,.75,goal=1e-6)
                item={"support":width,"l1_budget":budget,"by_precision":test_validation(raw["val"]+hidden["val"]*v)}
                trials.append((item,v))
        selected,delta=base_entry,np.zeros_like(gamma)
        audits,seen=[],set()
        with tempfile.TemporaryDirectory(dir=o.cache) as td:
            dest=Path(td)/"checkpoint.onnx"
            for proposed,v in sorted((t for t in trials if acceptable(t[0]) and robust_key(t[0])>robust_key(base_entry)),
                                     key=lambda t:robust_key(t[0]),reverse=True):
                new=(gamma+v).astype(gamma.dtype)
                if new.tobytes() in seen:
                    continue
                seen.add(new.tobytes())
                assert materialize(ckpt,dest,new,beta)==np.count_nonzero(new!=gamma)
                checked={**proposed,"by_precision":test_validation(forward_raw(dest,tok,cfg,q["val"],o.threads))}
                audits.append(checked)
                if acceptable(checked) and robust_key(checked)>robust_key(selected):
                    selected,delta=checked,v
                if len(audits)==3:
                    break
            actual=(gamma+delta).astype(gamma.dtype)
            edited=np.flatnonzero(actual!=gamma)
            if len(edited):
                assert materialize(ckpt,dest,actual,beta)==len(edited)
                qtest=forward_raw(dest,tok,cfg,q["test"],o.threads)
            else:
                qtest=raw["test"]
            for b in precision:
                replay[b][label]=qat.score_ranks(qtest,indices[b],lev[b],500)
        out["methods"][label]={"chosen":selected,"validation_trials":[base_entry,*[t for t,_ in trials]],
                               "physical_validation_trials":audits,
                               "stored_edits":[{"tensor":tensor,"coordinate":int(j),"stored_delta":float(actual[j]-gamma[j])} for j in edited]}
        print(label,selected,len(edited),flush=True)
    out["held_out"]={}
    for b in precision:
        r=candidate_report(qat,replay[b],y["test"],range(len(q["test"])))
        r["metrics"][1]="Partial recall@500"
        out["held_out"][b]=r
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
