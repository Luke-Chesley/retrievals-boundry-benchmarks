"""Fuse frozen semantic and contradiction evidence for product admission only."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from attribute_conflicts import grid, parse
from benchmark import encode
from semantic_relevance import gate, gate_paired, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets, run


def tokens(text):
    return set(re.findall(r"\w+",text.casefold()))


def features(B,docs,dv,Q,ce):
    lab=B["labels"]
    mask, _=grid(B,list(map(parse,docs)))
    i,j=np.nonzero(lab>=0)
    e5=(Q[i]*dv[B["idx"][i,j]]).sum(1)
    flat=[e5,ce]
    for z in (e5,ce):
        s=unpack(z,lab)
        top=np.max(s,axis=1)
        n=(lab>=0).sum(1)
        av=np.sum(np.where(lab>=0,s,0),axis=1)/n
        # Do not use labels for visibility or semantic features: lab>=0 marks the input-list slots.
        std=np.sqrt(np.sum(np.where(lab>=0,(s-av[:,None])**2,0),axis=1)/n)
        flat.extend([z-top[i],(z-av[i])/np.maximum(std[i],1e-4)])
    qt=list(map(tokens,B["titles"]))
    dt=list(map(tokens,docs))
    counts=np.array([(len(qt[a]&dt[d]),len(qt[a]),len(dt[d])) for a,d in zip(i,B["idx"][i,j])])
    shared,nq,nd=counts.T
    flat.extend([shared/np.maximum(nq,1),shared/np.maximum(nd,1),np.log1p(nq),np.log1p(nd)])
    flat.extend(mask[k][i,j] for k in ("accessory","attributes"))
    return np.column_stack(flat),i


def head(train, val, test, y, groups, cols, C):
    center=StandardScaler().fit(train[:,cols])
    w=1/np.bincount(groups)[groups]
    # Treat the four human judgment classes as distinct contributions,
    # without turning binary relevance into an ordinal surrogate.
    w=w*np.where(y==1,2,1)
    clf=LogisticRegression(C=C,max_iter=600)
    clf.fit(center.transform(train[:,cols]),y>=2,sample_weight=w/w.mean())
    return [clf.decision_function(center.transform(D[:,cols])) for D in (val,test)]


def main(c):
    P,docs,_=sample(c.cache,320,150,c.test_n,test_offset=c.offset)
    model,tok=assets(c.cache)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    opt=(64,c.threads,64,"esci-verifier")
    dv=encode(c.cache,"e5",cfg,docs,False,*opt)
    for k,B in P.items():
        ii,jj=np.nonzero(B["labels"]>=0)
        pairs=[(B["titles"][i],docs[B["idx"][i,j]]) for i,j in zip(ii,jj)]
        ce,_=run(pairs,model,tok,c.threads,c.cache)
        q=encode(c.cache,"e5",cfg,B["titles"],True,*opt)
        B["X"],B["groups"]=features(B,docs,dv,q,ce)
        print(k,len(pairs),flush=True)
    F,V,T=(P[k] for k in ("fit","val","test"))
    f,v,t=(B["labels"] for B in (F,V,T))
    vf,tf=V["X"],T["X"]
    # All coefficients, even the blend normalization, are fit-only.
    scale=StandardScaler().fit(F["X"][:,:2])
    candidates={"E5":(vf[:,0],tf[:,0]),"MiniLM":(vf[:,1],tf[:,1]),
                "equal_z":tuple(scale.transform(B[:,:2]).mean(1) for B in (vf,tf))}
    for name,cols in (("absolute",[0,1]),("relative",list(range(6))),
                      ("lexical",list(range(10))),("plus_flags",list(range(12)))):
        for C in (.03,.3):
            candidates[f"{name}:{C:g}"]=head(F["X"],vf,tf,f[f>=0],F["groups"],cols,C)
    out={}
    ev,et=[unpack(z,L) for z,L in zip(candidates["E5"],(v,t))]
    ecut=cutoff(ev,v)
    v_base=gate(ev,v,ecut)
    for k,(a,b) in candidates.items():
        a,b=unpack(a,v),unpack(b,t)
        cut=cutoff(a,v)
        actual=gate(b,t,cut)
        vc=gate(a,v,cut)
        guard=vc["irrelevant_pass"]<=v_base["irrelevant_pass"]+.0025
        # Keep frozen E5 ordering. Count the original top-ten slots each
        # gate would discard before any refill, broken out by judgment.
        top=np.argsort(-et,axis=1,kind="stable")[:,:10]
        top_y=np.take_along_axis(t,top,1)
        top_accept=np.take_along_axis(b,top,1)>=cut
        out[k]={"val":vc,"threshold":cut,"eligible":guard,"test":actual,
                "test_matched_floors":gate(b,t,cutoff(b,t)),
                "test_paired":gate_paired(b,et,t,cut,ecut),
                "test_original_top10_drops":{str(y):{"dropped":int(np.sum(~top_accept&(top_y==y))),
                                   "original_count":int(np.sum(top_y==y))} for y in range(4)}}
    eligible=[k for k,r in out.items() if r["eligible"]]
    winner=min(eligible,key=lambda k:(out[k]["val"]["complement_pass"],out[k]["val"]["irrelevant_pass"],k))
    result={"offset":c.offset,"queries":{k:len(B["titles"]) for k,B in P.items()},
            "selection":"minimize C pass with separate 95% E/S floors and I pass within 0.25 pp of E5",
            "chosen":winner,"variants":out}
    c.out.parent.mkdir(parents=True,exist_ok=True)
    p=c.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(c.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--offset",type=int,default=650)
    p.add_argument("--test-n",type=int,default=400)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,default=Path("results/gate_fusion/results.json"))
    main(p.parse_args())
