"""Compare shopping-specific score shaping against a raw cosine threshold."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from benchmark import encode
from semantic_relevance import gate, gate_paired, query_metrics, sample, threshold
from weight_edit import forward_raw, l2


def features(scores,qtext,titles,idx,labels):
    valid=labels>=0
    mid=np.nanmedian(np.where(valid,scores,np.nan),axis=1,keepdims=True)
    rel=scores-mid
    top=np.max(np.where(valid,scores,-np.inf),axis=1,keepdims=True)
    tokens=lambda s:set(re.findall(r"\w+",s.casefold()))
    digits=lambda s:{w for w in tokens(s) if any(c.isdigit() for c in w)}
    T=[tokens(p) for p in titles]
    D=[digits(p) for p in titles]
    v=np.zeros((*scores.shape,8),np.float32)
    v[:,:,0]=scores
    v[:,:,1]=rel
    v[:,:,2]=scores-top
    for r,q in enumerate(qtext):
        qtok=tokens(q); qnum=digits(q)
        for c in np.flatnonzero(valid[r]):
            p=idx[r,c]; shared=qtok&T[p]
            frac=len(shared)/max(len(qtok),1)
            jac=len(shared)/max(len(qtok|T[p]),1)
            v[r,c,3:]=[frac,jac,len(qnum-D[p]),bool(qnum and D[p] and not(qnum&D[p])),
                       np.log1p(len(T[p]))]
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--pilot",type=Path,default=Path("results/semantic_relevance/pilot.json"))
    p.add_argument("--out",type=Path,default=Path("results/semantic_relevance/gate-probe.json"))
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    pilot=json.loads(a.pilot.read_text())
    counts=[pilot["parts"][k]["queries"] for k in ("fit","val","test")]
    P,docs,_=sample(a.cache,*counts)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    folder=a.cache/"models"/("e5-"+cfg["revision"][:8])
    dv=encode(a.cache,"e5",cfg,docs,False,40,a.threads,64,"esci")
    for k,B in P.items():
        fp=hashlib.sha256(json.dumps(B["titles"],ensure_ascii=False).encode()).hexdigest()[:16]
        cached=a.cache/"esci"/f"{k}-raw-{fp}.npy"
        raw=(np.load(cached,allow_pickle=False) if cached.exists() else
             forward_raw(folder/"model.onnx",folder/"tokenizer.json",cfg,B["titles"],a.threads))
        scores=(l2(raw)[:,None,:]*dv[B["idx"]]).sum(2)
        B["X"]=features(scores,B["titles"],docs,B["idx"],B["labels"])
    fit=P["fit"]; valid=fit["labels"]>=0
    Y=fit["labels"][valid]
    menu={"cosine":lambda x:x[:,:,0],
          "centered":lambda x:.5*x[:,:,0]+.5*x[:,:,1]}
    recipes={}
    for width in (3,8):
        sc=StandardScaler().fit(fit["X"][valid,:width])
        x=sc.transform(fit["X"][valid,:width])
        for C in (.01,.1,1):
            model=LogisticRegression(C=C,max_iter=200)
            # Give each query equal base weight; emphasize false positives on complements.
            sample_weight=np.where(Y==1,3.,1.)/np.broadcast_to(
                valid.sum(1)[:,None],valid.shape)[valid]
            model.fit(x,Y>=2,sample_weight=sample_weight/sample_weight.mean())
            key=f"logistic-{width}-{C:g}"
            coef=(model.coef_[0]/sc.scale_).tolist()
            inter=float(model.intercept_[0]-np.dot(coef,sc.mean_))
            recipes[key]={"coefficients":coef,"intercept":inter}
            menu[key]=lambda x,coef=coef,inter=inter,width=width:x[:,:,:width]@coef+inter
    V=P["val"]; T=P["test"]; labels=T["labels"]
    val={}; thresholds={}
    for k,method in menu.items():
        v=method(V["X"])
        thresholds[k]=threshold(v,V["labels"])
        ranked=query_metrics(v,V["labels"])["ndcg10"]
        val[k]={"gate":gate(v,V["labels"],thresholds[k]),"ndcg10":float(ranked.mean())}
    # The probe is a filter, not a replacement for the original ranking.
    winner=min(val,key=lambda k:(val[k]["gate"]["complement_pass"],
                                  val[k]["gate"]["irrelevant_pass"],-val[k]["ndcg10"]))
    base=menu["cosine"](T["X"])
    out={"winner":winner,"validation":val,"thresholds":thresholds,"recipes":recipes,"test":{}}
    for k,f in menu.items():
        y=f(T["X"])
        out["test"][k]={"gate":gate(y,labels,thresholds[k]),
                        "vs_cosine":gate_paired(y,base,labels,thresholds[k],thresholds["cosine"])}
    # Descriptive operating curves sweep TEST scores just to measure separation
    # at comparable recall. These are not threshold choices for deployment.
    out["matched_recall_diagnostic"]={}
    for target in (.90,.95,.975):
        row={}
        for k in dict.fromkeys(["cosine",winner]):
            y=menu[k](T["X"])
            row[k]=gate(y,labels,threshold(y,labels,target))
        out["matched_recall_diagnostic"][str(target)]=row
    a.out.write_text(json.dumps(out,indent=2)+"\n")
    print("Selected product relevance gate:",winner)
