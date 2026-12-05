"""Validate tail swap count by realized final-head quality, not candidate recall."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from fit_wands_cutoff_lp import blocks, forward_raw, materialize, replay_fresh_heads
from wands_cutoff_tail_policy import bound


def select(head,audit):
    """No net extra known Irrelevant; then choose Exact slots and lowest churn."""
    base=head["identity"]
    eligible=[name for name,value in head.items()
              if value["known_irrelevant"]<=base["known_irrelevant"]]
    return max(eligible,key=lambda name:(head[name]["known_exact"],-audit[name]))


def run(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    source=json.loads(o.fit_report.read_text())
    if (source["model"],source["model_revision"],source["catalog_size"])!=(o.model,cfg["revision"],len(titles)):
        raise ValueError("Incorrect source fit")
    edits=source["methods"]["admit"]["stored_edits"]
    if not edits:
        raise ValueError("No edit to calibrate")
    target=gamma.copy()
    for e in edits:
        if e["tensor"]!=tensor:
            raise ValueError("Expected physical scale edits")
        target[e["coordinate"]]+=np.float32(e["stored_delta"])
    old=qat.score_ranks(forward_raw(ckpt,tok,cfg,q["val"],o.threads),docs,127,2000)
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"patched.onnx"
        assert materialize(ckpt,fn,target,beta)==len(edits)
        new=qat.score_ranks(forward_raw(fn,tok,cfg,q["val"],o.threads),docs,127,2000)
    states={"identity":old[:,:500]}
    for m in (1,2,4,8,16):
        states[f"cap_{m}"]=np.asarray([bound(a,b,m) for a,b in zip(old,new)])
    states["unbounded"]=new[:,:500]
    counts={k:sum(500-len(set(a)&set(b)) for a,b in zip(states["identity"],r)) for k,r in states.items()}
    heads=replay_fresh_heads(o.cache,o.threads,states,q["val"],titles,y["val"],o.progress,"wands_validation")
    chosen=select(heads["by_arm"],counts)
    out={"scope":"Only validation WANDS queries. Use the exact same physically selected BGE edit, rerank shared per-query union, compare harm-controlled budget caps and identity, then pick the final policy without seeing test outcomes.",
         "model":o.model,"locked_fit_report":o.fit_report.name,
         "owned_candidate_replacements":counts,"validation_heads":heads,"winner":chosen}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(chosen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--fit-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--progress",type=Path)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
