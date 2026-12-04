"""Sweep code widths for sparse closed-cohort locality and baseline quality."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from run import physical_beta, rank, raw_vectors, top500, unit
from wands_boundary import metrics
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def code(x,k):
    s=np.maximum(np.abs(x).max(axis=1,keepdims=True),1e-12)/k
    return np.clip(np.rint(x/s),-k,k).astype(np.int16)


def guard_limit(raw,j,sign,levels):
    vmax=np.max(abs(raw),axis=1)
    v=raw[:,j]
    if np.any(abs(v)>=vmax):return 0.
    step=vmax/levels;n=np.rint(v/step)
    return max(0.,float(np.min(np.minimum(sign*((n+.5*sign)*step-v),vmax-sign*v)))*(1.-2e-4))


def find(raw,doc,i,item,levels,rows):
    q=raw[i]
    boundary=np.max(abs(q));s=boundary/levels
    z=code(q[None,:],levels)[0]
    score=doc@z.astype(np.float32)
    offers=[]
    for j,v in enumerate(q):
        if abs(v)>=boundary:continue
        for sign in (-1,1):
            cap=min(guard_limit(raw[rows],j,sign,levels),boundary-sign*v,.8)
            if cap<1e-9:continue
            threshold=int(np.rint((v+sign*cap)/s))
            for k in range(int(z[j])+sign,threshold+sign,sign):
                mag=sign*((k-.5*sign)*s-v)+2e-7
                if not 0<mag<cap:
                    continue
                if rank(score+(k-z[j])*doc[:,j],item)<=500:
                    offers.append((mag,j,sign*mag))
                    break
    return sorted(offers)


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);src=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(src),tk,cfg,Q,o.threads)
    q=unit(raw)
    fit=[i for i,x in enumerate(Q) if not held_out(x)]
    hold=np.array([i for i,x in enumerate(Q) if held_out(x)])
    qfit=sorted(fit,key=lambda i:hashlib.sha256(("quant-plateau:"+normalized_query(Q[i])).encode()).digest())[32:]
    def measure(z):
        a=top500(z[hold])
        return np.asarray([metrics(row,R[i]) for i,row in zip(hold,a)]).mean(0).tolist()
    baseline=q@d.T
    out={"float32_test_metrics":measure(baseline),"widths":{}}
    for width in o.bits:
        levels=2**(width-1)-1
        qcodes=code(raw,levels);doc=unit(code(d,levels).astype(np.float32))
        orig=unit(qcodes.astype(np.float32))@doc.T
        triples=[]
        for i in qfit:
            rr=np.argsort(-orig[i],kind="stable")
            for r in range(500,520):
                d0=int(rr[r])
                if R[i].get(d0)==3:
                    triples.append((r+1,i,d0));break
        trials=[]
        for r,i,item in sorted(triples)[:o.cases]:
            g=np.array([k for k in range(len(Q)) if k!=i])
            choices=find(raw,doc,i,item,levels,g)
            state={"before":r,"offers":len(choices)}
            if choices:
                _,j,delta=choices[0]
                m=onnx.load(str(src));_,actual=physical_beta(m,j,delta)
                z=raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads)
                codes=code(z,levels)
                p=unit(codes.astype(np.float32))@doc.T
                state.update({"actual_rank":rank(p[i],item),"bitwise_same_other_scores":int(np.all(p[g]==orig[g],axis=1).sum()),
                              "other_query_count":len(g),"actual_delta":actual})
            trials.append(state)
        out["widths"][str(width)]={"test_metrics":measure(orig),"eligible_targets":len(triples),"trials":trials}
        print(width,len(triples),sum("actual_rank" in x for x in trials),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/precision-sweep.json"))
    p.add_argument("--bits",nargs="+",type=int,default=(6,8,10))
    p.add_argument("--cases",type=int,default=12)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
