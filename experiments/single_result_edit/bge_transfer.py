"""Repeat a one-weight repair in BGE retrieval on full FiQA."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import K, drift, edits, make_target, physical_beta, rank, raw_vectors, study_delta, top500, unit
from benchmark import dataset, encode


def run(o):
    import onnx
    from tokenizers import Tokenizer
    ids,D,queries,train,test,_=dataset(o.cache,"fiqa")
    cfg=json.loads(Path("models.json").read_text())["bge"]
    path=o.cache/"models"/("bge-"+cfg["revision"][:8])
    ckpt=path/"model.onnx"
    tk=Tokenizer.from_file(str(path/"tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    d=encode(o.cache,"bge",cfg,D,False,48,o.threads,128,"fiqa")
    order=sorted(train,key=lambda q:hashlib.sha256(("bge-single-edit:"+q).encode()).digest())
    keys=[*order[:128],*sorted(test)]
    texts=[queries[q] for q in keys]
    qr=raw_vectors(str(ckpt),tk,cfg,texts,o.threads)
    baseline=unit(qr)@d.T
    orig=top500(baseline)
    docs={k:i for i,k in enumerate(ids)}
    relevant=[{docs[v]:3 for v,y in train[k].items() if y>0 and v in docs} for k in order[:128]]
    guard=np.arange(32)
    held=np.arange(128,len(keys))
    report={"documents":len(ids),"heldout_queries":len(held),"trial_family":"BGE final LayerNorm bias float",
            "target_trials":[]}
    used=set()
    for lo,hi in ((501,520),(550,600),(700,850)):
        target=make_target(unit(qr),d,range(32,128),relevant,lo,hi,used)
        if not target:
            report["target_trials"].append({"rank_band":[lo,hi],"status":"no positive target"})
            continue
        before,i,item=target;used.add(i)
        options=sorted(edits(qr[i],d,item,.8),key=lambda x:abs(x[1]))[:20]
        candidates=[]
        for j,delta in options:
            go=top500(study_delta(qr[guard],d,j,delta))
            risk=sum(500-len(np.intersect1d(a,b,assume_unique=True)) for a,b in zip(go,orig[guard]))
            candidates.append((int(risk),abs(delta),j,delta))
        if not options:
            report["target_trials"].append({"rank_band":[lo,hi],"original_rank":before,"status":"no one-weight repair with cap"})
            continue
        risk,_,j,delta=min(candidates)
        change=onnx.load(str(ckpt));_,dlt=physical_beta(change,j,delta)
        new=raw_vectors(change.SerializeToString(),tk,cfg,texts,o.threads)
        check=qr.copy();check[:,j]+=dlt
        err=float(np.max(abs(check-new)))
        if err>.004:
            raise ValueError("Unexpected physical edit")
        s=unit(new)@d.T
        r=top500(s)
        report["target_trials"].append({"rank_band":[lo,hi],"original_rank":before,"target_new_rank":rank(s[i],item),
          "parameter_index":j,"parameter_delta":dlt,"exact_replay_max_error":err,
          "mean_guard_swaps":risk/len(guard),"heldout":drift(baseline,s,orig,r,held)})
        print(before,rank(s[i],item),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(report,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/bge-fiqa.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
