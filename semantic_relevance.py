"""Public ESCI title-only semantic relevance and direct E5 checkpoint edits."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from benchmark import BM25, bootstrap, download, encode
from weight_edit import forward_raw, l2, model_info
from weight_lab import write_checkpoint

REV="7916cdf6ab75a462e77f20ab40428a10923998d5"
SOURCE=f"https://media.githubusercontent.com/media/amazon-science/esci-data/{REV}/shopping_queries_dataset/"
LABELS={"I":0,"C":1,"S":2,"E":3}
SHA256={"examples":"4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
        "products":"25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265"}


def normalized_query(q):
    return " ".join(q.casefold().split())


def key_order(q):
    return hashlib.sha256(("esci-semrel-v1:"+q).encode()).digest()


def sample(cache,fit_n,val_n,test_n,test_offset=0,*,return_ids=False,locale="us"):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    if locale not in ("us","es","jp"):
        raise ValueError("Expected a locale from the released ESCI benchmark")
    folder=cache/"esci"
    for name in ("examples","products"):
        path=folder/f"{name}.parquet"
        download(SOURCE+f"shopping_queries_dataset_{name}.parquet",path)
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256[name]:
                raise ValueError(f"Unexpected ESCI {name} digest")
    ex=pq.read_table(folder/"examples.parquet",
                     columns=["query","product_id","esci_label","product_locale","small_version","split"],
                     filters=[("product_locale","=",locale),("small_version","=",1)])
    queries={}; rows={"train":{},"test":{}}
    for q,d,y,_,_,split in zip(*(col.to_pylist() for col in ex.columns)):
        k=normalized_query(q)
        queries[k]=q
        if split not in rows:
            raise ValueError(f"Unexpected split {split}")
        label=LABELS[y]
        old=rows[split].setdefault(k,{}).get(d,-1)
        rows[split][k][d]=max(label,old)
    overlap=set(rows["train"]) & set(rows["test"])
    tr=sorted(set(rows["train"])-overlap,key=key_order)
    te=sorted(rows["test"],key=key_order)
    parts={"fit":tr[:fit_n],"val":tr[fit_n:fit_n+val_n],"test":te[test_offset:test_offset+test_n]}
    wanted={d for part,qs in parts.items() for q in qs
            for d in rows["test" if part=="test" else "train"][q]}
    pt=pq.read_table(folder/"products.parquet",columns=["product_id","product_title","product_locale"],
                     filters=[("product_locale","=",locale)])
    pt=pt.filter(pc.is_in(pt["product_id"],value_set=pa.array(sorted(wanted))))
    products={d:re.sub(r"\s+"," ",t).strip() for d,t,_ in zip(*(x.to_pylist() for x in pt.columns)) if t}
    ids=sorted(products)
    index={d:i for i,d in enumerate(ids)}
    padded={}
    for part,qs in parts.items():
        examples=[]
        for q in qs:
            vals=rows["test" if part=="test" else "train"][q]
            row=[(index[d],g) for d,g in sorted(vals.items()) if d in index]
            if len(row)>1:
                examples.append((q,row))
        width=max((len(row) for _,row in examples), default=0)
        label=np.full((len(examples),width),-1,np.int8)
        ix=np.zeros((len(examples),width),np.int32)
        for i,(_,row) in enumerate(examples):
            ix[i,:len(row)],label[i,:len(row)]=map(np.asarray,zip(*row))
        padded[part]={"titles":[queries[q] for q,_ in examples],"qkeys":[q for q,_ in examples],
                      "idx":ix,"labels":label}
    result = (padded,[products[d] for d in ids],len(overlap))
    return (*result, ids) if return_ids else result


def query_metrics(scores,lab):
    order=np.argsort(-np.where(lab>=0,scores,-np.inf),axis=1,kind="stable")[:,:10]
    y=np.take_along_axis(lab,order,1)
    # Exact > Substitute; complements and irrelevant both miss product intent.
    gain=np.select([y==3,y==2],[3.,1.],0.)
    ideal=np.sort(lab,1)[:,::-1][:,:10]
    best=np.select([ideal==3,ideal==2],[3.,1.],0.)
    disc=1/np.log2(np.arange(2,2+gain.shape[1]))
    out={"ndcg10":(gain@disc)/np.maximum(best@disc,1)}
    for name,p,n in (("acceptable_vs_complement",lab>=2,lab==1),
                     ("acceptable_vs_irrelevant",lab>=2,lab==0),
                     ("exact_vs_substitute",lab==3,lab==2)):
        valid=p[:,:,None]&n[:,None,:]
        diff=scores[:,:,None]-scores[:,None,:]
        cnt=valid.sum(axis=(1,2))
        val=(((diff>0)+.5*(diff==0))*valid).sum(axis=(1,2))
        out[name]=np.divide(val,cnt,out=np.full(len(cnt),np.nan),where=cnt>0)
    return out


def gate(scores,lab,threshold):
    return {k:float((scores[m]>=threshold).mean()) if m.any() else None for k,m in
            (("acceptable_recall",lab>=2),("exact_recall",lab==3),("substitute_recall",lab==2),
             ("complement_pass",lab==1),("irrelevant_pass",lab==0))}


def gate_paired(new,old,lab,new_cut,old_cut):
    rng=np.random.default_rng(1234)
    resamples=rng.integers(0,len(lab),size=(2000,len(lab)))
    out={}
    for k,mask in (("acceptable_recall",lab>=2),("exact_recall",lab==3),("substitute_recall",lab==2),
                   ("complement_pass",lab==1),("irrelevant_pass",lab==0)):
        n=mask.sum(1)
        delta=((new>=new_cut)&mask).sum(1)-((old>=old_cut)&mask).sum(1)
        if not n.sum():
            continue
        den=n[resamples].sum(1)
        sample=delta[resamples].sum(1)[den>0]/den[den>0]
        out[k]={"n":int(n.sum()),"delta":float(delta.sum()/n.sum()),
                "ci":[float(v) for v in np.quantile(sample,[.025,.975])]}
    return out


def threshold(scores,lab,target=.95):
    return float(np.quantile(scores[lab>=2],1-target,method="lower"))


def train(raw,doc,lab,components,g,b):
    rng=np.random.default_rng(1778)
    inds,dd,ww=[],[],[]
    for i,row in enumerate(lab):
        # Pair directions are judged-only. Weight each query equally.
        pairs=[]
        for hi,lo,weight in components:
            candidates=np.array([(p,n) for p in np.flatnonzero(np.isin(row,hi))
                                 for n in np.flatnonzero(np.isin(row,lo))],dtype=int)
            if len(candidates):
                chosen=rng.choice(len(candidates),min(22,len(candidates)),replace=False)
                pairs.extend((p,n,weight/len(chosen)) for p,n in candidates[chosen])
        if pairs:
            p,n,w=map(np.asarray,zip(*pairs))
            inds.extend([i]*len(w))
            dd.extend(doc[i,p.astype(int)]-doc[i,n.astype(int)])
            ww.extend(w/w.sum())
    i=np.asarray(inds); diff=np.asarray(dd,np.float32); w=np.asarray(ww,np.float32)
    w/=w.sum()
    h=(raw-b)/g
    x=h[i]
    q0=raw[i]
    dim=len(g)
    def objective(p,reg):
        q=q0+x*p[:dim].astype(np.float32)+p[dim:].astype(np.float32)
        norm=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
        u=q/norm
        boost=25*(u*diff).sum(1)
        coeff=-25*w*expit(-boost)
        grad=(diff-u*(u*diff).sum(1,keepdims=True))*coeff[:,None]/norm
        return float(w@np.logaddexp(0,-boost)+.5*reg*(p@p)),np.r_[(grad*x).sum(0),grad.sum(0)]+reg*p
    fits={}
    for reg in (.04,.2):
        sol=minimize(objective,np.zeros(2*dim),args=(reg,),jac=True,method="L-BFGS-B",
                     options={"maxiter":50,"gtol":1e-6})
        assert np.isfinite(sol.x).all()
        fits[reg]=tuple(y.astype(np.float32) for y in (sol.x[:dim],sol.x[dim:]))
    return fits


def train_gate(raw,docs,lab,g,b):
    """Fit direct weights to a global high-retention scoring problem."""
    i,j=np.nonzero(lab>=0)
    y=np.where(lab[i,j]>=2,1.,-1.).astype(np.float32)
    d=docs[i,j]
    h=((raw-b)/g)[i]
    q0=raw[i]
    dim=len(g)
    base=(d*l2(q0)).sum(1)
    initial=float(np.quantile(base[y>0],.05))
    w=np.select([lab[i,j]>=2,lab[i,j]==1],[4.,2.],1.).astype(np.float32)
    totals=np.bincount(i,weights=w,minlength=len(lab))
    w=w/totals[i]; w/=w.sum()
    def obj(p,reg):
        q=q0+h*p[:dim].astype(np.float32)+p[dim:2*dim].astype(np.float32)
        norm=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
        u=q/norm
        cosine=(u*d).sum(1)
        margin=25*y*(cosine-initial-p[-1])
        c=-25*w*y*expit(-margin)
        grad=(d-u*cosine[:,None])*c[:,None]/norm
        return float(w@np.logaddexp(0,-margin)+.5*reg*(p@p)),np.r_[
            (grad*h).sum(0),grad.sum(0),-c.sum()]+reg*p
    fits={}
    for reg in (.04,.2):
        sol=minimize(obj,np.zeros(2*dim+1),args=(reg,),jac=True,method="L-BFGS-B",
                     options={"maxiter":55,"gtol":1e-6})
        assert np.isfinite(sol.x).all()
        fits[reg]=(sol.x[:dim].astype(np.float32),sol.x[dim:2*dim].astype(np.float32))
    return fits


def record(now,base):
    out={}
    for k in now:
        valid=np.isfinite(now[k])&np.isfinite(base[k])
        x,y=now[k][valid],base[k][valid]
        out[k]=dict(n=len(x),value=float(x.mean()),frozen=float(y.mean()),
                    delta=float((x-y).mean()),ci=bootstrap(x-y,1234).tolist())
    return out


def main(o):
    cfg=json.loads(Path("models.json").read_text())["e5"]
    model=o.cache/"models"/("e5-"+cfg["revision"][:8])
    path,tok=model/"model.onnx",model/"tokenizer.json"
    P,docs,overlap=sample(o.cache,o.fit,o.val,o.test)
    print("Loaded",len(docs),"titles;", {k:len(v["titles"]) for k,v in P.items()},flush=True)
    dv=encode(o.cache,"e5",cfg,docs,False,40,o.threads,64,"esci")
    _,_,(g,b)=model_info(path)
    for k,B in P.items():
        fp=hashlib.sha256(json.dumps(B["titles"],ensure_ascii=False).encode()).hexdigest()[:16]
        out=o.cache/"esci"/(f"{k}-raw-{fp}.npy")
        if not out.exists():
            np.save(out,forward_raw(path,tok,cfg,B["titles"],o.threads),allow_pickle=False)
        B["raw"]=np.load(out,allow_pickle=False)
        B["docs"]=dv[B["idx"]]
    score=lambda B,newg,newb:(B["docs"]*l2((B["raw"]-b)/g*newg+newb)[:,None,:]).sum(2)
    standard=[((3,),(2,),1),((3,2),(1,0),1),((1,),(0,),.25)]
    focused=[((3,),(2,),1),((3,2),(1,),4),((3,2),(0,),1)]
    edits={"frozen":(g,b)}
    for tag,comps in (("ordinal",standard),("complement",focused)):
        fits=train(P["fit"]["raw"],P["fit"]["docs"],P["fit"]["labels"],comps,g,b)
        for reg,(dg,db) in fits.items():
            for amp in (.5,1.):
                edits[f"{tag}-{reg:g}-{amp:g}"]=(g+amp*dg,b+amp*db)
    for reg,(dg,db) in train_gate(P["fit"]["raw"],P["fit"]["docs"],P["fit"]["labels"],g,b).items():
        for amp in (.5,1.):
            edits[f"gate-{reg:g}-{amp:g}"]=(g+amp*dg,b+amp*db)
    control={k:score(B,g,b) for k,B in P.items()}
    val=P["val"]["labels"]
    table={}; cut={}
    for k,(gg,bb) in edits.items():
        s=score(P["val"],gg,bb)
        m={q:float(np.nanmean(v)) for q,v in query_metrics(s,val).items()}
        cut[k]=threshold(s,val)
        table[k]={"ranking":m,"gate":gate(s,val,cut[k]),"threshold":cut[k]}
    base=table["frozen"]["ranking"]["ndcg10"]
    eligible=[k for k,v in table.items() if v["ranking"]["ndcg10"]>=base-.005]
    select=lambda keys:min(keys,key=lambda k:(table[k]["gate"]["complement_pass"],
                                               -table[k]["ranking"]["ndcg10"]))
    winner=select(eligible)
    diagnostics=[select([k for k in edits if k.startswith(prefix)]) for prefix in ("ordinal","complement","gate")]
    te=P["test"]; y0=query_metrics(control["test"],te["labels"])
    result={}
    for k in dict.fromkeys([winner,"frozen",*diagnostics]):
        gg,bb=edits[k]
        details={}
        if k=="frozen":
            sc=control["test"]
        else:
            ckpt=o.cache/"esci"/f"e5-{k}.onnx"
            staging=ckpt.with_suffix(".staging.onnx")
            count=write_checkpoint(path,staging,{"g":gg-g,"b":bb-b},np.empty(0,dtype=int))
            staging.replace(ckpt)
            actual=forward_raw(ckpt,tok,cfg,te["titles"],o.threads)
            raw=(te["raw"]-b)/g*gg+bb
            np.testing.assert_allclose(actual,raw,rtol=3e-5,atol=3e-5)
            sc=(te["docs"]*l2(actual)[:,None,:]).sum(2)
            details={"changed":count,"physical_max_error":float(np.max(abs(actual-raw))),
                     "gamma":gg.tolist(),"beta":bb.tolist()}
        result[k]={"ranking":record(query_metrics(sc,te["labels"]),y0),
                   "test_gate":gate(sc,te["labels"],cut[k]),
                   "gate_vs_frozen":gate_paired(sc,control["test"],te["labels"],cut[k],cut["frozen"]),
                   **details}
    lexical=BM25(docs)(te["titles"])
    bm_score=np.take_along_axis(lexical,te["idx"],1)
    result["bm25"]={"ranking":record(query_metrics(bm_score,te["labels"]),y0)}
    return {"dataset_revision":REV,"model_revision":cfg["revision"],"title_count":len(docs),
            "train_test_normalized_query_overlap_purged":overlap,"winner":winner,
            "parts":{k:{"queries":len(B["titles"]),"labels":{c:int((B["labels"]==z).sum()) for c,z in LABELS.items()}}
                     for k,B in P.items()},"validation":table,"test":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/semantic_relevance/pilot.json"))
    p.add_argument("--fit",type=int,default=200)
    p.add_argument("--val",type=int,default=100)
    p.add_argument("--test",type=int,default=250)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--prepare-only",action="store_true")
    o=p.parse_args()
    if o.prepare_only:
        P,docs,_=sample(o.cache,o.fit,o.val,o.test)
        print({p:len(b["titles"]) for p,b in P.items()},len(docs))
    else:
        result=main(o)
        o.out.parent.mkdir(exist_ok=True,parents=True)
        pending=o.out.with_suffix(".partial.json")
        pending.write_text(json.dumps(result,indent=2)+"\n")
        pending.replace(o.out)
        print("Winner",result["winner"],flush=True)
