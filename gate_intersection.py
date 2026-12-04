"""Calibrate an intersection: frozen cosine, complement gate, and irrelevant gate."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from benchmark import encode
from semantic_relevance import gate, gate_paired, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets, run


def search(V,lab,has):
    """Validation only: exactly count group acceptance for predeclared grid."""
    eps=1e-6
    m=lab>=0
    y=lab[m]
    pos=y>=2
    v={k:s[m] for k,s in V.items()}
    cut0=cutoff(V["e5"],lab)
    i0=float((v["e5"][y==0]>=cut0).mean())
    grid=[]
    for name in ("e5","c","i"):
        pr=(.002,.01,.025,.05,.075,.10,.15) if name=="e5" else (.01,.025,.05,.10,.20,.35)
        vals=np.quantile(v[name][pos],pr,method="lower")
        grid.append([None,*sorted(set(map(float,vals)))])
    chosen={}
    for names in has:
        keys=tuple(("e5","c","i").index(k) for k in names)
        floors=[grid[k][1:] if k==0 else grid[k] for k in range(3)]
        # E5 is required for every non-baseline policy.
        for a in floors[0]:
            for b in floors[1] if 1 in keys else [None]:
                for c in floors[2] if 2 in keys else [None]:
                    limits=dict(zip(("e5","c","i"),(float(a),b,c)))
                    if any(limits[k] is None for k in names):
                        continue
                    passmask=np.logical_and.reduce([v[k]>=limits[k] for k in names])
                    e,s,comp,irr=[float(passmask[y==k].mean()) for k in (3,2,1,0)]
                    if e+eps<.95 or s+eps<.95 or irr>i0+.0025:
                        continue
                    rank=(comp,irr,-min(e,s))
                    if names not in chosen or rank<chosen[names][0]:
                        chosen[names]=(rank,{k:limits[k] for k in names})
    return {"e5":{"e5":cut0},**{"+".join(names):w for names,(_,w) in chosen.items()}}


def margins(A,limits,scales):
    return np.minimum.reduce([(A[k]-v)/scales[k] for k,v in limits.items()])


def main(o):
    P,docs,_=sample(o.cache,320,150,400,test_offset=o.offset)
    model,tok=assets(o.cache)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    opts=(64,o.threads,64,"esci-verifier")
    dv=encode(o.cache,"e5",cfg,docs,False,*opts)
    for key,B in P.items():
        y=B["labels"]
        i,j=np.nonzero(y>=0)
        pairs=[(B["titles"][u],docs[B["idx"][u,v]]) for u,v in zip(i,j)]
        _,B["H"]=run(pairs,model,tok,o.threads,o.cache)
        q=encode(o.cache,"e5",cfg,B["titles"],True,*opts)
        B["e5"]=unpack((q[i]*dv[B["idx"][i,j]]).sum(1),y)
        B["groups"]=i
        B["yf"]=y[y>=0]
        print(key,len(pairs),flush=True)
    F,V,T=P["fit"],P["val"],P["test"]
    std=StandardScaler().fit(F["H"])
    for name,negative in (("c",1),("i",0)):
        use=(F["yf"]==negative)|(F["yf"]>=2)
        w=1/np.bincount(F["groups"][use])[F["groups"][use]]
        lr=LogisticRegression(C=.1,max_iter=800)
        lr.fit(std.transform(F["H"][use]),F["yf"][use]>=2,sample_weight=w/w.mean())
        for B in (V,T):
            B[name]=unpack(lr.decision_function(std.transform(B["H"])),B["labels"])
    v,t=V["labels"],T["labels"]
    policies=search({k:V[k] for k in ("e5","i","c")},v,(("e5","c"),("e5","i"),("e5","c","i")))
    scales={k:max(1e-7,float(V[k][v>=0].std())) for k in ("e5","i","c")}
    old=margins(T,policies["e5"],scales)
    result={}
    for k,limits in policies.items():
        a,b=margins(V,limits,scales),margins(T,limits,scales)
        result[k]={"thresholds":limits,"val":gate(a,v,0),"test":gate(b,t,0),
                   "test_matched":gate(b,t,cutoff(b,t)),"paired_test":gate_paired(b,old,t,0,0)}
    best=min(result,key=lambda k:(result[k]["val"]["complement_pass"],
                                  result[k]["val"]["irrelevant_pass"],k!="e5"))
    out={"offset":o.offset,"queries":{k:len(B["titles"]) for k,B in P.items()},
         "chosen":best,"policies":result,"scaled_margins":scales}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/gate_fusion/intersection-fresh.json"))
    p.add_argument("--offset",type=int,default=650)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
