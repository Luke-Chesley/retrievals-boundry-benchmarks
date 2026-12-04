"""Test a fixed two-ranker fusion using only the actual 500 served candidates."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import BM25, bootstrap, dataset
from weight_edit import DATA, MODELS, forward_raw, l2
from weight_lab import bundle, top500


def rank_metrics(B, order, lex, k=60):
    def desc(scores):
        return np.argsort(-scores,axis=1,kind="stable")
    dense=desc(np.take_along_axis(B["side"][B["test"]],order,axis=1))
    bm=desc(np.take_along_axis(lex,order,axis=1))
    rank=np.arange(1,order.shape[1]+1)[None,:]
    signal=1/(k+rank)
    rr=np.zeros_like(dense,dtype=np.float64)
    np.put_along_axis(rr,dense,np.broadcast_to(signal,rr.shape),axis=1)
    rr_lex=np.zeros_like(rr)
    np.put_along_axis(rr_lex,bm,np.broadcast_to(signal,rr.shape),axis=1)
    candidates=B["labels"][B["test"]]
    discount=1/np.log2(np.arange(2,12))
    out={}
    for name,r in (("minilm",dense),("bm25",bm),("rrf",desc(rr+rr_lex))):
        selected=np.take_along_axis(order,r[:,:10],axis=1)
        gain=np.exp2(np.take_along_axis(candidates,selected,axis=1).astype(np.float32))-1
        out[name]=(gain@discount)/B["rank_denom"][B["test"]]
    return out


def estimate(x,y):
    a=x-y
    return dict(delta=float(a.mean()),ci=bootstrap(a,1234).tolist(),absolute=float(x.mean()),
                baseline=float(y.mean()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/ranker_followup/fusion.json"))
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    cfg=json.loads(Path("models.json").read_text())
    results={}
    for ds in DATA:
        _,corpus,*_=dataset(a.cache,ds)
        results[ds]={}
        for base in MODELS:
            B=bundle(a.cache,base,cfg,ds,a.threads,fit_test=False)
            lex=BM25(corpus)(B["texts"])
            f=a.cache/"models"/(base+"-"+cfg[base]["revision"][:8])
            tok=f/"tokenizer.json"
            q=forward_raw(f/"model.onnx",tok,cfg[base],B["texts"],a.threads)
            frozen=rank_metrics(B,top500(l2(q)@B["doc"].T),lex)
            report=json.loads(Path(f"results/weight_lab/distill/{base}.json").read_text())
            name=report["results"][report["winners"]["set"]]["checkpoint_file"]
            q=forward_raw(a.cache/name,tok,cfg[base],B["texts"],a.threads)
            edited=rank_metrics(B,top500(l2(q)@B["doc"].T),lex)
            results[ds][base]={"frozen_bm25":estimate(frozen["bm25"],frozen["minilm"]),
                               "frozen_rrf":estimate(frozen["rrf"],frozen["minilm"]),
                               "edited_rrf":estimate(edited["rrf"],frozen["minilm"]),
                               "edited_rrf_vs_frozen_rrf":estimate(edited["rrf"],frozen["rrf"])}
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
