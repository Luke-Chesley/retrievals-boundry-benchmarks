"""Distinguish helpful from opposing E5 channels, and score reversible attenuation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from dense_geometry import unit
from wands_boundary import metrics
from wands_transfer import data, held_out, normalized_query, wands_embeddings
from semantic_relevance import record


def split(text):
    if held_out(text):
        return "test"
    return "fit" if hashlib.sha256(("contrast-fit:"+normalized_query(text)).encode()).digest()[0]<170 else "val"


def directions(q,d,rels,i):
    x=[]
    for j in i:
        p=[a for a,y in rels[j].items() if y==3]
        n=[a for a,y in rels[j].items() if y==0]
        if p and n:
            x.append(q[j]*(d[p].mean(0)-d[n].mean(0)))
    return np.mean(x,axis=0),len(x)


def run(o):
    queries,docs,_,rels,_,_=data(o.cache)
    q,d=wands_embeddings(o.cache,queries,docs,o.threads)
    split_names=np.array(list(map(split,queries)))
    f,v,t=[np.flatnonzero(split_names==k) for k in ("fit","val","test")]
    signal,n=directions(q,d,rels,f)
    score=q[np.r_[v,t]]@d.T
    order=lambda s:np.argsort(-s,axis=1,kind="stable")[:,:500]
    measures=("exact_recall500","partial_recall500","judgment_coverage","irrelevant_count","unjudged_count")
    ids=np.r_[v,t]
    measure=lambda r:np.array([metrics(rr,rels[j]) for rr,j in zip(r,ids)])
    base=measure(order(score))
    del score
    results={"frozen":base}
    max_size=32
    tags={}
    for sign,rank in (("supporting",np.argsort(-signal,kind="stable")),("opposing",np.argsort(signal,kind="stable"))):
        for nchan in (16,max_size):
            remove=rank[:nchan]
            for scale in (0.,.5):
                tag=f"{sign}:{nchan}:scale{scale:g}"
                # The same diagonal attenuation is applied before independently normalizing
                # query and item sides. Scale is per-vector, not a score interpolation.
                q1=q[ids].copy();d1=d.copy()
                q1[:,remove]*=scale;d1[:,remove]*=scale
                results[tag]=measure(order(unit(q1)@unit(d1).T))
                tags[tag]=remove.tolist()
                print(tag,flush=True)
    valid={}
    result={"splits":{k:int(np.sum(split_names==k)) for k in ("fit","val","test")},
            "fit_contrast_queries":n,"channels":tags,"variants":{}}
    val=np.arange(len(v))
    test=np.arange(len(v),len(ids))
    for k,m in results.items():
        if m[val,1].mean()>=base[val,1].mean()-.0025:
            valid[k]=m[val,0].mean()
        rows=lambda x,j:dict(zip(measures,x[j].T))
        result["variants"][k]={"validation":record(rows(m,val),rows(base,val)),
                               "test":record(rows(m,test),rows(base,test))}
    result["selected"]=max(valid,key=lambda k:(valid[k],k=="frozen"))
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/e5-signed-geometry.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
