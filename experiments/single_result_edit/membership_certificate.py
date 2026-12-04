"""Retrospective exact-arithmetic top-500 locality certificate for one bias coordinate."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from robust_neighborhood import feasible
from run import K, make_target, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def upper_witness(base,ranked,axis,value,block=24):
    for off in range(0,len(base),block):
        rows=np.arange(off,min(off+block,len(base)))
        b=base[rows]
        rank0=ranked[rows]
        t=b+value*axis[None,:]
        masked=np.ones(t.shape,bool)
        masked[np.arange(len(rows))[:,None],rank0]=False
        worst_ix=np.argmin(np.take_along_axis(t,rank0,axis=1),axis=1)
        best=np.argmax(np.where(masked,t,-np.inf),axis=1)
        worst=rank0[np.arange(len(rows)),worst_ix]
        violation=t[np.arange(len(rows)),best]-t[np.arange(len(rows)),worst]
        good=np.flatnonzero(violation>1e-9)
        if len(good):
            a=good[0]
            same_gap=b[a,worst[a]]-b[a,best[a]]
            slope=axis[best[a]]-axis[worst[a]]
            if slope>0:
                return float(same_gap/slope)
    return None


def run(o):
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    q0,d=wands_embeddings(o.cache,Q,D,o.threads)
    d=d.astype(np.float64)
    ids=[i for i,q in enumerate(Q) if not held_out(q)]
    test=np.asarray([i for i,q in enumerate(Q) if held_out(q)])
    order=sorted(ids,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    target=make_target(q0,d,order[32:],R,o.lo,o.hi,set())
    before,i,item=target
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    tok=Tokenizer.from_file(str(f/"tokenizer.json"))
    tok.enable_truncation(max_length=64);tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(f/"model.onnx"),tok,cfg,Q,o.threads).astype(np.float64)
    baseline=raw@d.T
    test_scores=baseline[test]
    top=top500(test_scores)
    out={"target_rank":int(rank(baseline[i],item)),"heldout_queries":len(test),"dimensions":d.shape[1],
         "max_coefficient_change":o.cap,"tested_signed_directions":int(2*d.shape[1]),
         "target_feasible_signed_directions":0,"blocked_by_membership_witness":0,
         "unexcluded_coordinates":[]}
    margin=[]
    for j in range(d.shape[1]):
        for sign in (-1,1):
            a=d[:,j]
            segments=feasible(a,baseline[i],item,sign,o.cap)
            if not segments:
                continue
            out["target_feasible_signed_directions"]+=1
            first=segments[0][0]
            limit=upper_witness(test_scores,top,a*sign,first)
            if limit is not None and limit < first-1e-9:
                out["blocked_by_membership_witness"]+=1
                margin.append(first-limit)
            else:
                out["unexcluded_coordinates"].append({"coordinate":j,"sign":sign,"target_entry_threshold":first})
    if margin:
        out["smallest_gap_between_guard_failure_and_target_entry"]=min(margin)
    out["statement"]="A witness is a fixed originally inside-outside pair that has already reversed before the target can first enter. Each comparison is affine in the signed bias; it cannot reverse back at larger steps on the same direction. Exact arithmetic on stored vectors, with strict margins; not a theorem about arbitrary weight edits."
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,indent=2)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/membership-certificate.json"))
    p.add_argument("--lo",type=int,default=501)
    p.add_argument("--hi",type=int,default=520)
    p.add_argument("--cap",type=float,default=.8)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
