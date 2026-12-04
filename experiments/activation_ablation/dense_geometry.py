"""Ablate normalized E5 output channels and measure full-catalog candidate changes."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np

from wands_transfer import data, held_out, wands_embeddings
from wands_boundary import metrics
from semantic_relevance import record


def unit(a):
    return a/np.maximum(1e-12,np.linalg.norm(a,axis=1,keepdims=True))


def discover(q,d,rel,fit,n):
    measured=[]
    for i in fit:
        a=[j for j,y in rel[i].items() if y==3]
        b=[j for j,y in rel[i].items() if y==0]
        if a and b:
            measured.append(q[i]*(d[a].mean(0)-d[b].mean(0)))
    c=np.asarray(measured).mean(0)
    energy=(q[fit]**2).mean(0)
    masked={"contrast":np.argsort(-np.abs(c),kind="stable")[:n],
            "high_energy":np.argsort(-energy,kind="stable")[:n],
            "low_energy":np.argsort(energy,kind="stable")[:n]}
    rng=np.random.default_rng(983)
    masked["random"]=rng.choice(q.shape[1],n,replace=False)
    eorder=np.argsort(energy)
    top=set(masked["contrast"])
    bands=np.array_split(eorder,8)
    control=[]
    for b in bands:
        n0=len(set(b)&top)
        others=[i for i in b if i not in top]
        control.extend(rng.choice(others if len(others)>=n0 else b,n0,replace=False))
    masked["energy_band_control"]=np.asarray(control)
    return masked,energy,len(measured)


def physical(cache,texts,ids):
    import onnx
    from onnx import helper,numpy_helper
    import onnxruntime as ort
    from tokenizers import Tokenizer
    spec=json.loads(Path("models.json").read_text())["e5"]
    folder=cache/"models"/("e5-"+spec["revision"][:8])
    m=onnx.load(str(folder/"model.onnx"))
    original=m.graph.output[0].name
    dim=384
    v=np.ones(dim,np.float32);v[ids]=0
    m.graph.initializer.append(numpy_helper.from_array(v,"activation_lab_channel_mask"))
    out=original+"_activation_lab"
    m.graph.node.append(helper.make_node("Mul",[original,"activation_lab_channel_mask"],[out]))
    m.graph.output[0].name=out
    onnx.checker.check_model(m)
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    tk=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    z=tk.encode_batch([spec["query_prefix"]+t for t in texts])
    at=np.array([x.attention_mask for x in z],np.int64)
    inp={"input_ids":np.array([x.ids for x in z],np.int64),"attention_mask":at,
         "token_type_ids":np.zeros_like(at)}
    configs=[str(folder/"model.onnx"),m.SerializeToString()]
    ret=[]
    for c in configs:
        s=ort.InferenceSession(c,sess_options=opt,providers=["CPUExecutionProvider"])
        a=s.run(None,{k.name:inp[k.name] for k in s.get_inputs()})[0]
        ret.append(unit(((a*at[:,:,None]).sum(1)/at.sum(1,keepdims=True)).astype(np.float32)))
    expected=ret[0].copy()
    expected[:,ids]=0
    return float(np.max(abs(unit(expected)-ret[1])))


def run(o):
    Q,D,_,R,_,_=data(o.cache)
    QV,DV=wands_embeddings(o.cache,Q,D,o.threads)
    fit=np.flatnonzero([not held_out(t) for t in Q])
    test=np.flatnonzero([held_out(t) for t in Q])
    masks,energy,fit_pairs=discover(QV,DV,R,fit,o.channels)
    q0=QV[test]
    frozen=q0@DV.T
    idx=np.argsort(-frozen,axis=1,kind="stable")[:,:500]
    fields=("exact_recall500","partial_recall500","judgment_coverage","irrelevant_count","unjudged_count")
    measure=lambda r:dict(zip(fields,np.asarray([metrics(row,R[i]) for row,i in zip(r,test)]).T))
    old=measure(idx)
    out={"channels":o.channels,"fit_queries":len(fit),"fit_contrast_queries":fit_pairs,
         "test_queries":len(test),"documents":len(D),"variants":{}}
    for name,removed in masks.items():
        q=q0.copy();q[:,removed]=0;q=unit(q)
        # Cached dense vectors are unit length. Dot with q directly is equivalent to
        # physically masking both sides without renormalizing the doc index, so
        # explicitly recompute surviving document norms for the both-side case.
        q_only=q@DV.T
        no_docs=DV.copy();no_docs[:,removed]=0
        doc_only=q0@unit(no_docs).T
        both=q@unit(no_docs).T
        for side,sim in (("query",q_only),("document",doc_only),("both",both)):
            rank=np.argsort(-sim,axis=1,kind="stable")[:,:500]
            stability=np.asarray([np.intersect1d(a,b).size/500 for a,b in zip(rank,idx)])
            out["variants"][f"{name}:{side}"]={"removed_channels":removed.tolist(),
                 "query_energy_removed":float(energy[removed].sum()),
                 "mean_top500_overlap":float(stability.mean()),"metrics":record(measure(rank),old)}
        print(name,flush=True)
    err=physical(o.cache,Q[:8],masks["contrast"])
    if err>1e-5:
        raise AssertionError(f"Mask equivalence {err}")
    out["physical_graph_max_abs_error"]=err
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/e5-geometry.json"))
    p.add_argument("--channels",type=int,default=32)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
