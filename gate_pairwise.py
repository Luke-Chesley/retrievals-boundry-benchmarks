"""Anchored same-query pairwise gate; explicitly weight the complements and hard misses."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from benchmark import encode
from gate_fusion import features
from semantic_relevance import gate, gate_paired, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets, run


def pair_table(x,y,groups,mode):
    diff,weights,categories,base=[],[],[],[]
    for i in np.unique(groups):
        pool=np.flatnonzero(groups==i)
        rows=[]
        for pos in (2,3):
            for neg in (0,1):
                a,b=pool[y[pool]==pos],pool[y[pool]==neg]
                if not len(a) or not len(b):
                    continue
                # Hard polarity within each positive/negative class; deterministic.
                if mode=="edge":
                    a=a[np.argsort(x[a,0],kind="stable")[:4]]
                    b=b[np.argsort(-x[b,0],kind="stable")[:4]]
                pairs=np.array([(j,k) for j in a for k in b],np.int64)
                if len(pairs)>32:
                    rng=np.random.default_rng(int(i)+2331+8*pos+neg)
                    pairs=pairs[rng.choice(len(pairs),32,replace=False)]
                rows.append((pairs,neg))
        for pairs,neg in rows:
            A,B=pairs.T
            p=x[A]-x[B]
            base.extend(p[:,0])
            diff.extend(p[:,1:])
            weights.extend(np.full(len(p),1./len(rows)/len(p)))
            categories.extend(np.full(len(p),neg))
    return np.asarray(diff),np.asarray(base),np.asarray(weights),np.asarray(categories)


def fit_tables(X,y,groups):
    result={}
    for mode in ("ordinary","edge"):
        D,base,w,neg=pair_table(X,y,groups,mode)
        for cw in (1.,3.):
            mass=w*np.where(neg==1,cw,1.);mass/=mass.sum()
            for reg in (.05,.2,1.):
                def objective(x):
                    margin=base+D@x
                    loss=mass@np.logaddexp(0.,-margin) + .5*reg*(x@x)
                    grad=-(D.T@(mass*expit(-margin)))+reg*x
                    return float(loss),grad
                opt=minimize(objective,np.zeros(D.shape[1]),jac=True,method="L-BFGS-B")
                if not opt.success or not np.isfinite(opt.x).all():
                    raise ValueError(f"pair objective failed: {opt.message}")
                result[f"{mode}/C{cw:g}/reg{reg:g}"]=opt.x
    return result


def main(o):
    P,docs,_=sample(o.cache,320,150,o.test_n,test_offset=o.offset)
    model,tok=assets(o.cache);cfg=json.loads(Path("models.json").read_text())["e5"]
    opt=(64,o.threads,64,"esci-verifier")
    dv=encode(o.cache,"e5",cfg,docs,False,*opt)
    for k,B in P.items():
        i,j=np.nonzero(B["labels"]>=0)
        pairs=[(B["titles"][a],docs[B["idx"][a,b]]) for a,b in zip(i,j)]
        ce,_=run(pairs,model,tok,o.threads,o.cache)
        q=encode(o.cache,"e5",cfg,B["titles"],True,*opt)
        B["X"],B["g"]=features(B,docs,dv,q,ce)
        print(k,len(pairs),flush=True)
    F,V,T=[P[k] for k in ("fit","val","test")]
    N=StandardScaler().fit(F["X"])
    vc,tc=V["labels"],T["labels"]
    Xf,Xv,Xt=[N.transform(B["X"]) for B in (F,V,T)]
    fits=fit_tables(Xf,F["labels"][F["labels"]>=0],F["g"])
    fits["frozen"]=np.zeros(Xf.shape[1]-1)
    uv,ut=[unpack(X[:,0],L) for X,L in ((Xv,vc),(Xt,tc))]
    c0=cutoff(uv,vc)
    vanilla=gate(uv,vc,c0)
    out={}
    for k,w in fits.items():
        a,b=[unpack(X[:,0]+X[:,1:]@w,L) for X,L in ((Xv,vc),(Xt,tc))]
        c=cutoff(a,vc);g=gate(a,vc,c)
        out[k]={"validation":g,"eligible":g["irrelevant_pass"]<=vanilla["irrelevant_pass"]+.0025,
                "test":gate(b,tc,c),"test_matched_floors":gate(b,tc,cutoff(b,tc)),
                "paired_against_frozen":gate_paired(b,ut,tc,c,c0),"coefficient":w.tolist(),"threshold":c}
    eligible=[k for k,v in out.items() if v["eligible"]]
    chosen=min(eligible,key=lambda k:(out[k]["validation"]["complement_pass"],
                    out[k]["validation"]["irrelevant_pass"],k!="frozen"))
    result={"test_offset":o.offset,"queries":{k:len(B["titles"]) for k,B in P.items()},
            "feature_mean":N.mean_.tolist(),"feature_scale":N.scale_.tolist(),"chosen":chosen,"variants":out}
    o.out.parent.mkdir(parents=True,exist_ok=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/gate_fusion/pairwise-fresh.json"))
    p.add_argument("--offset",type=int,default=650)
    p.add_argument("--test-n",type=int,default=400)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
