"""Validation-only cap for deploying an already fitted physical WANDS cutoff edit."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize, replay_fresh_heads


def bound(old, edited, max_swaps, k=500, protect=450):
    """Keep the old head, admit only actual edited promotions from original reserve."""
    old_top=list(map(int,old[:k]))
    edited_top=set(map(int,edited[:k]))
    reserve=set(map(int,old[k:]))
    # Keep old order for untouched candidates; rank minima retain original priority.
    promote=[int(j) for j in edited[:k] if j in reserve]
    eligible=[j for j in old_top[protect:] if j not in edited_top]
    position={int(j):i for i,j in enumerate(edited)}
    tail_position={j:i for i,j in enumerate(old_top)}
    eligible.sort(key=lambda j:(position.get(j,len(edited)),tail_position[j]),reverse=True)
    move=min(max_swaps,len(promote),len(eligible))
    evict=set(eligible[:move])
    out=[j for j in old_top if j not in evict]+promote[:move]
    assert len(out)==k and len(set(out))==k and set(old_top[:protect])<=set(out)
    return out


def run(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    report=json.loads(o.fit_report.read_text())
    if (report["model"],report["model_revision"],report["catalog_size"])!=(o.model,cfg["revision"],len(titles)):
        raise ValueError("Expected the same physical WANDS benchmark")
    edits=report["methods"]["admit"]["stored_edits"]
    if not edits:
        raise ValueError("The validation winner was identity; no patch to bound")
    patch=gamma.copy()
    for e in edits:
        if e["tensor"]!=tensor:
            raise ValueError("Wrong stored initializer")
        patch[e["coordinate"]]+=np.float32(e["stored_delta"])
    old={k:qat.score_ranks(forward_raw(ckpt,tok,cfg,q[k],o.threads),docs,127,2000) for k in ("val","test")}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"patch.onnx"
        assert materialize(ckpt,fn,patch,beta)==len(edits)
        edited={k:qat.score_ranks(forward_raw(fn,tok,cfg,q[k],o.threads),docs,127,2000) for k in ("val","test")}
    vi=range(len(q["val"]))
    old_top=old["val"][:,:500]
    ov=qat.measure(old_top,y["val"],vi).mean(0)

    def stats(r):
        return {"delta":(qat.measure(r,y["val"],vi).mean(0)-ov).tolist(),
                "candidate_replacements":sum(500-len(set(a)&set(b)) for a,b in zip(old_top,r))}

    trials=[{"budget":0,**stats(old_top)}]
    for m in (1,2,4,8,16):
        r=[bound(a,b,m) for a,b in zip(old["val"],edited["val"])]
        trials.append({"budget":m,**stats(r)})
    good=[t for t in trials if t["delta"][1]>=-.0025 and t["delta"][2]>=-.0025 and t["delta"][3]<=0.]
    best=max(good,key=lambda t:(t["delta"][0],-t["candidate_replacements"],-t["budget"]))
    report_arms={"identity":old["test"][:,:500],"unbounded":edited["test"][:,:500],
                 "bounded":np.asarray([bound(a,b,best["budget"]) for a,b in zip(old["test"],edited["test"])])}
    metrics=candidate_report(qat,report_arms,y["test"],range(len(q["test"])))
    metrics["metrics"][1]="Partial recall@500"
    assert metrics["by_arm"]["unbounded"]==report["held_out"]["by_arm"]["admit"]
    out={"scope":"Restrict a locked physical patch's swaps to original retriever ranks 451–500 vs 501–2000. Candidates must also enter or leave actual edited top 500. Preserve untouched candidate order. No additional fitted weights or test selection.",
         "model":o.model,"locked_fit_report":o.fit_report.name,"stored_weights":len(edits),"validation_trials":trials,
         "chosen":best,"unbounded_validation":stats(edited["val"][:,:500]),"held_out":metrics}
    if o.head_progress:
        out["held_out_heads"]=replay_fresh_heads(o.cache,o.threads,report_arms,q["test"],titles,
                                               y["test"],o.head_progress,"wands_tail_"+o.model,True)
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--fit-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--head-progress",type=Path)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
