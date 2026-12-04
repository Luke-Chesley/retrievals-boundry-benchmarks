"""Fit a lightweight ranker on old domains, transfer to ArguAna without tuning."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from benchmark import BM25, dataset, encode
from expanded_data import load
from ranker_expansion import descending, heads, metrics, ranks_for, reciprocal, stats
from retriever_adapter import select_queries
from weight_edit import split

SEED=4927


def features(rank, sides, lex, texts):
    side=np.take_along_axis(sides,rank,axis=1)
    lexical=np.take_along_axis(lex,rank,axis=1)
    def z(x):
        return np.clip((x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6),-4,8)
    sp,lp=z(side),z(lexical)
    rn=reciprocal(descending(side))*60
    rl=reciprocal(descending(lexical))*60
    rf=np.broadcast_to(60/(60+np.arange(1,rank.shape[1]+1)),rn.shape)
    length=np.clip((np.log1p([len(t.split()) for t in texts])-2.8)/2,-1.5,1.5)[:,None]
    coverage=(lexical>0).mean(1,keepdims=True)-.5
    return np.stack([rn,rl,rf,sp,lp,rn*rl,abs(rn-rl),
                     rn*length,rl*length,rn*coverage,rl*coverage],axis=2).astype(np.float32)


def prepare(cache,name,config,threads):
    if name in ("nfcorpus","scifact"):
        ids,docs,queries,tr,te,_=dataset(cache,name)
        trids,test=select_queries(queries,tr,te,1200,1234)
        fit,val=split(trids)
        keys=trids+test
    else:
        ids,docs,queries,te=load(cache,name)
        tr,fit,val={},set(),set()
        keys=sorted(q for q,x in te.items() if any(v>0 for v in x.values()))
    texts=[queries[k] for k in keys]
    opts=(48,threads,128,name)
    enc=lambda model,items,query:encode(cache,model,config[model],items,query,*opts)
    E=enc("e5",texts,True); D=enc("e5",docs,False)
    side=enc("minilm",texts,True)@enc("minilm",docs,False).T
    lex=BM25(docs)(texts)
    index={d:i for i,d in enumerate(ids)}
    same=np.array([index.get(q,-1) if name=="arguana" else -1 for q in keys])
    rank=ranks_for(E,D,same)
    Y=np.zeros((len(keys),len(ids)),np.int8)
    for i,q in enumerate(keys):
        for d,g in (tr if q in tr else te)[q].items():
            if d in index:
                Y[i,index[d]]=g
    ideal=np.sort(Y,axis=1)[:,-10:][:,::-1]
    den=np.maximum((np.exp2(ideal.astype(np.float64))-1)@(1/np.log2(np.arange(2,12))),1)
    rec=np.maximum((Y>0).sum(1),1)
    return dict(X=features(rank,side,lex,texts), Y=Y, rank=rank,
                rrf=heads(rank,side,lex)["rrf2"],den=den,rec=rec,parts={
                    "fit":np.flatnonzero([q in fit for q in keys]),
                    "val":np.flatnonzero([q in val for q in keys]),
                    "test":np.flatnonzero([q in te for q in keys])})


def sample(B):
    rng=np.random.default_rng(SEED)
    xs,ws=[],[]
    for i in B["parts"]["fit"]:
        grade=B["Y"][i,B["rank"][i]]
        rankings=np.lexsort((np.arange(len(grade)),-B["X"][i,:,0]-B["X"][i,:,1]))
        local=[]
        pos=rankings[grade[rankings]>0][:16]
        for p in pos:
            candidates=rankings[grade[rankings]<grade[p]]
            if not len(candidates):
                continue
            neg=np.unique(np.r_[candidates[:12],rng.choice(candidates,min(12,len(candidates)),False)])
            local.append(B["X"][i,p]-B["X"][i,neg])
        if local:
            local=np.concatenate(local)
            xs.append(local); ws.append(np.full(len(local),1/len(local)))
    return np.concatenate(xs),np.concatenate(ws)/len(xs),len(xs)


def fit(bundles):
    data=[sample(B) for B in bundles.values()]
    X=np.concatenate([x for x,_,_ in data]).astype(np.float64)
    w=np.concatenate([w for _,w,_ in data])/len(data)
    scale=np.sqrt(w@(X**2))
    X/=np.maximum(scale,1e-6)
    menu={"rrf2":None}
    for featureset,keep in (("simple",3),("context",X.shape[1])):
        A=X[:,:keep]
        for reg in (.03,.3,3):
            def obj(p):
                margins=A@p
                return float(w@np.logaddexp(0,-margins)+.5*reg*(p@p)), A.T@(-w*expit(-margins))+reg*p
            bounds=[(0,None)]*min(5,keep)+[(None,None)]*max(0,keep-5)
            sol=minimize(obj,np.zeros(keep),jac=True,method="L-BFGS-B",bounds=bounds)
            if not sol.success:
                raise RuntimeError(sol.message)
            full=np.zeros(X.shape[1])
            full[:keep]=sol.x/np.maximum(scale[:keep],1e-6)
            menu[f"{featureset}-{reg:g}"]=full
    return menu,{name:z for name,(_,_,z) in zip(bundles,data)}


def scored(B,which,weight):
    ix=B["parts"][which]
    ranked=B["rrf"][ix] if weight is None else np.take_along_axis(
        B["rank"][ix],descending(B["X"][ix]@weight),1)
    return metrics(ranked,B["Y"][ix],B["den"][ix],B["rec"][ix])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/ranker_expansion/adaptive.json"))
    p.add_argument("--fresh",nargs="*",choices=("arguana","fiqa"),default=[])
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    cfg=json.loads(Path("models.json").read_text())
    datasets={name:prepare(a.cache,name,cfg,a.threads) for name in ("nfcorpus","scifact")}
    menu,n=fit(datasets)
    values={k:np.mean([scored(B,"val",v).mean(0) for B in datasets.values()],0).tolist()
            for k,v in menu.items()}
    winner=max(values,key=lambda k:values[k][0])
    diagnostic=max((k for k in values if k!="rrf2"),key=lambda k:values[k][0])
    for fresh in a.fresh:
        datasets[fresh]=prepare(a.cache,fresh,cfg,a.threads)
    report={"validation_eligible_queries":n,"val":values,"winner":winner,"best_learned":diagnostic,
            "recipe":{k:None if v is None else v.tolist() for k,v in menu.items()},
            "test":{d:{k:stats(scored(B,"test",menu[k]),scored(B,"test",None))
                       for k in dict.fromkeys([winner,diagnostic])} for d,B in datasets.items()}}
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(winner,diagnostic,flush=True)
