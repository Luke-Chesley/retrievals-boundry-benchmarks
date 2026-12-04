"""Test the complementary repair: remove one known Irrelevant returned item."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from run import K, drift, physical_beta, rank, raw_vectors, study_delta, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def proposals(q,d,item,k,limit):
    d=d.astype(np.float64)
    s=d@q.astype(np.float64)
    old=rank(s,item)
    gap=s[item]-s
    out=[]
    for j in range(d.shape[1]):
        for sign in (-1,1):
            axis=d[:,j]*sign
            grad=axis[item]-axis
            t=np.divide(-gap,grad,out=np.full_like(gap,np.inf),where=grad!=0)
            v=np.flatnonzero((t>=0)&(t<limit)&(np.arange(len(d))!=item))
            v=v[np.argsort(t[v],kind="stable")]
            steps=np.where(grad[v]>0,-1,1)
            at_zero=t[v]==0
            steps[at_zero]=np.where((grad[v[at_zero]]>0)&(v[at_zero]<item),-1,
                    np.where((grad[v[at_zero]]<0)&(v[at_zero]>item),1,0))
            ranks=old+np.cumsum(steps)
            found=np.flatnonzero(ranks>k)
            for i in found[:8]:
                end=t[v[i]]; nxt=t[v[i+1]] if i+1<len(v) else limit
                bump=min(.00015,max(2e-7,(nxt-end)*.35))
                if rank(s+(end+bump)*axis,item)>k:
                    out.append((j,float(sign*(end+bump))))
                    break
    return out


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"));tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    score=unit(raw)@d.T;old=top500(score)
    fit=[i for i,s in enumerate(Q) if not held_out(s)]
    val=np.array(sorted(fit,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest()))
    hold=np.array([i for i,s in enumerate(Q) if held_out(s)])
    out={"heldout_queries":len(hold),"methods":{}}
    used=set()
    for low,high,cut in ((490,500,K),(350,400,K),(5,10,10)):
        opts=[]
        for i in val[32:]:
            if i in used:continue
            for j in range(low-1,high):
                item=int(old[i,j])
                if R[i].get(item)==0:
                    opts.append((-(j+1),i,item))
        if not opts:
            out["methods"][f"{low}-{high}"]={"status":"no judged target"};continue
        neg,i,target=min(opts);used.add(i)
        prior=-neg
        cand=sorted(proposals(raw[i],d,target,cut,o.cap),key=lambda v:abs(v[1]))[:24]
        best=None
        for j,q in cand:
            r=top500(study_delta(raw[val[:32]],d,j,q))
            c=int(np.any(old[val[:32],:10]!=r[:,:10],axis=1).sum())
            n=sum(K-np.intersect1d(a,b,assume_unique=True).size for a,b in zip(old[val[:32]],r))
            t=(n,c,abs(q),j,q)
            best=t if best is None or t<best else best
        ans={"before":prior,"required_outside":cut,"candidates":len(cand)}
        if best:
            _,_,_,j,q=best
            m=onnx.load(str(ckpt));_,dv=physical_beta(m,j,q)
            z=unit(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))@d.T;r=top500(z)
            ans.update({"after":rank(z[i],target),"parameter_index":j,"parameter_delta":dv,
                        "other_queries":drift(score,z,old,r,hold)})
        out["methods"][f"{low}-{high}"]=ans
        print(low,prior,ans.get("after"),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/demotion.json"))
    p.add_argument("--cap",type=float,default=.8)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
