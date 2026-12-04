"""Search one physical E5 bias that repairs a miss on three related phrasings."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from run import K, drift, make_target, physical_beta, rank, raw_vectors, study_delta, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def feasible(a,base,item,sign,cap):
    """Connected intervals where the target's linear score is inside top K."""
    slope=(a[item]-a)*sign
    gap=base[item]-base
    t=np.divide(-gap,slope,out=np.full_like(gap,np.inf),where=slope!=0)
    v=np.flatnonzero((t>=0)&(t<cap)&(np.arange(len(a))!=item))
    v=v[np.argsort(t[v],kind="stable")]
    if not len(v):
        return [(0.,cap)] if rank(base,item)<=K else []
    tt,at=np.unique(t[v],return_index=True)
    swaps=np.where(slope[v]>0,-1,1)
    at_zero=t[v]==0
    # The initial rank already includes only earlier IDs in exact ties.
    swaps[at_zero]=np.where((slope[v[at_zero]]>0)&(v[at_zero]<item),-1,
                    np.where((slope[v[at_zero]]<0)&(v[at_zero]>item),1,0))
    dn=np.add.reduceat(swaps,at)
    counts=rank(base,item)+np.r_[0,np.cumsum(dn)]
    cuts=np.r_[0.,tt,cap]
    return [(float(cuts[j]),float(cuts[j+1])) for j in np.flatnonzero(counts<=K)
            if cuts[j+1]>cuts[j]+1e-8]


def intersect(x,y):
    a=b=0;z=[]
    while a<len(x) and b<len(y):
        low=max(x[a][0],y[b][0]);high=min(x[a][1],y[b][1])
        if high>low+1e-7:
            z.append((low,high))
        if x[a][1]<y[b][1]:
            a+=1
        else:
            b+=1
    return z


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    cached,docs=wands_embeddings(o.cache,Q,D,o.threads)
    pool=[i for i,s in enumerate(Q) if not held_out(s)]
    held=np.array([i for i,s in enumerate(Q) if held_out(s)])
    order=sorted(pool,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    target=make_target(cached,docs,order[32:],R,501,520,set())
    before,i,item=target
    phrases=[Q[i],"I need "+Q[i],"shopping for "+Q[i]]
    guard_idx=np.array(order[:32])
    q=phrases+[Q[i] for i in guard_idx]+[Q[i] for i in held]
    ht=np.arange(35,len(q))
    cfg=json.loads(Path("models.json").read_text())["e5"]
    folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
    ckpt=folder/"model.onnx"
    tokenizer=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tokenizer,cfg,q,o.threads)
    s=unit(raw)@docs.T;old=top500(s)
    exact=raw[:3].astype(np.float64)@docs.T.astype(np.float64)
    cap=o.cap
    out={"original_ranks":[rank(x,item) for x in s[:3]],"max_single_weight_edit":cap,"policies":{}}
    proposals=[]
    for j in range(docs.shape[1]):
        a=docs[:,j].astype(np.float64)
        for sign in (-1,1):
            common=[(0.,cap)]
            for score in exact:
                common=intersect(common,feasible(a,score,item,sign,cap))
                if not common:
                    break
            if common:
                low,high=common[0]
                delta=sign*(low+min(.0001,(high-low)/4))
                if all(rank(z+delta*a,item)<=K for z in exact):
                    proposals.append((abs(delta),j,delta))
    out["feasible_single_coordinates"]=len(proposals)
    G=np.arange(3,35)
    if proposals:
        tracker=[]
        for mag,j,delta in sorted(proposals)[:24]:
            r=top500(study_delta(raw[G],docs,j,delta))
            c=sum(500-np.intersect1d(a,b,assume_unique=True).size for a,b in zip(r,old[G]))
            tracker.append((int(c),mag,j,delta))
        for k,proposal in (("minimum_delta",min(tracker,key=lambda x:x[1])),("guard_selected",min(tracker))):
            _,_,j,delta=proposal
            m=onnx.load(str(ckpt));_,step=physical_beta(m,j,delta)
            z=unit(raw_vectors(m.SerializeToString(),tokenizer,cfg,q,o.threads))@docs.T
            r=top500(z)
            out["policies"][k]={"coordinate":j,"weight_delta":step,"new_variant_ranks":[rank(x,item) for x in z[:3]],
                               "other_queries":drift(s,z,old,r,ht)}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/robust-neighborhood.json"))
    p.add_argument("--cap",type=float,default=.8)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
