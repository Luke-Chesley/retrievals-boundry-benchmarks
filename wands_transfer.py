"""Natural cross-dataset test of title and structured product color evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np

from benchmark import BM25, download, encode
from semantic_relevance import gate, gate_paired, normalized_query, record
from semantic_verifier import cutoff
from attribute_conflicts import parse, signals

REV = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
HASH = {
    "label":"c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
    "product":"d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
    "query":"63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
}
COLORS = set("black white blue green red yellow orange pink purple brown gray beige teal navy gold silver".split())
CORE = {"color"}
EXPANDED = CORE | {"basecolor","upholsterycolor","topcolor","framecolor","finish"}
LABELS = {"Irrelevant":0,"Partial":2,"Exact":3}


def colors(s):
    return set(re.findall(r"[a-z]+",s.casefold().replace("grey","gray"))) & COLORS


def attribute_colors(metadata):
    core, all_colors = set(),set()
    for chunk in metadata.split("|"):
        k,sep,v = chunk.partition(":")
        k=k.casefold().strip()
        if sep and k in EXPANDED:
            c=colors(v)
            all_colors |= c
            if k in CORE:
                core |= c
    return core,all_colors


def conflict(wanted,known):
    return len(wanted)==1 and len(known)==1 and wanted.isdisjoint(known)


def data(cache):
    def rows(kind):
        p=cache/"wands"/f"{kind}.csv"
        download(f"https://raw.githubusercontent.com/wayfair/WANDS/{REV}/dataset/{kind}.csv",p)
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=HASH[kind]:
                raise ValueError(f"WANDS {kind} digest mismatch")
        with p.open(newline="",encoding="utf-8") as f:
            yield from csv.DictReader(f,delimiter="\t")
    p=sorted(rows("product"),key=lambda x:int(x["product_id"]))
    q=sorted(rows("query"),key=lambda x:int(x["query_id"]))
    pids={r["product_id"]: i for i,r in enumerate(p)}
    qids={r["query_id"]: i for i,r in enumerate(q)}
    rel=[{} for _ in q]
    collisions=set()
    n=0
    for row in rows("label"):
        n+=1
        qi=qids[row["query_id"]]
        d=rel[qi]
        i=pids[row["product_id"]]
        y=LABELS[row["label"]]
        if i in d and d[i]!=y:
            collisions.add((qi,i))
        d[i]=y
    for qi,i in collisions:
        del rel[qi][i]
    return [r["query"] for r in q],[r["product_name"] for r in p],[r["product_features"] for r in p],rel,n,len(collisions)


def held_out(query):
    return hashlib.sha256(("wands-color-v1:"+normalized_query(query)).encode()).digest()[0] >= 64


def gates(scores,labs,c):
    x=gate(scores,labs,c)
    return {"exact_retained":x["exact_recall"],"partial_retained":x["substitute_recall"],
            "irrelevant_passed":x["irrelevant_pass"]}


def ndcg(scores,labels):
    order=np.argsort(-np.where(labels>=0,scores,-np.inf),axis=1,kind="stable")[:,:10]
    got=np.take_along_axis(labels,order,1)
    ideal=np.sort(labels,axis=1)[:,::-1][:,:10]
    gain=lambda y:np.select([y==3,y==2],[3.,1.],0.)
    discount=1/np.log2(np.arange(2,2+got.shape[1]))
    return (gain(got)@discount)/np.maximum(1,gain(ideal)@discount)


def wands_embeddings(cache,q,D,threads):
    cfg=json.loads(Path("models.json").read_text())["e5"]
    opt=(64,threads,64,"wands-color-v1")
    # Length-ordered durable chunks. Restore original order for judgment lookup.
    order=np.array(sorted(range(len(D)),key=lambda i:(len(D[i]),i)))
    blocks=[]
    for offset in range(0,len(D),2048):
        js=order[offset:offset+2048]
        blocks.append(encode(cache,"e5",cfg,[D[i] for i in js],False,*opt))
    dv=np.empty_like(np.concatenate(blocks,axis=0))
    dv[order]=np.concatenate(blocks,axis=0)
    qv=encode(cache,"e5",cfg,q,True,*opt)
    return qv,dv


def run(o):
    Q,D,M,rel,raw_judgments,conflicting_pairs=data(o.cache)
    active=[i for i,rs in enumerate(rel) if rs]
    width=max(map(len,rel))
    labels=np.full((len(active),width),-1,np.int8)
    idx=np.zeros(labels.shape,np.int32)
    masks={k:np.zeros(labels.shape,bool) for k in ("esci_rules","title","structured","core","agreement","union")}
    tc=list(map(colors,D))
    meta=list(map(attribute_colors,M))
    dp=list(map(parse,D))
    for i,qi in enumerate(active):
        q=Q[qi]
        qc=colors(q)
        qp=parse(q)
        for j,(d,lab) in enumerate(sorted(rel[qi].items())):
            idx[i,j]=d
            labels[i,j]=lab
            title=conflict(qc,tc[d]); strict=conflict(qc,meta[d][0]); broad=conflict(qc,meta[d][1])
            for k,v in (("esci_rules",bool(signals(qp,dp[d]))),("title",title),("structured",broad),
                        ("core",strict),("agreement",title and broad),("union",title or broad)):
                masks[k][i,j]=v
    vt=np.asarray([held_out(Q[i]) for i in active])
    q=[Q[i] for i in active]
    scores={}
    if "bm25" in o.models:
        scores["bm25"]=np.stack([v[idx[i]] for i,v in enumerate(BM25(D)(q))])
    if "e5" in o.models:
        qv,dv=wands_embeddings(o.cache,q,D,o.threads)
        scores["e5"]=np.stack([dv[ids]@v for ids,v in zip(idx,qv)])
    valid=labels>=0
    main={"revision":REV,"queries":{"validation":int((~vt).sum()),"test":int(vt.sum())},
          "documents":len(D),"judgments":int(valid.sum()),"raw_judgments":raw_judgments,
          "conflicting_pairs_dropped":conflicting_pairs,"label_counts":{},
          "flag_counts":{},"models":{}}
    for name,s in {"validation":~vt,"test":vt}.items():
        main["label_counts"][name]={k:int(np.sum(labels[s]==v)) for k,v in LABELS.items()}
        main["flag_counts"][name]={rule:{k:int(np.sum(m[s]&(labels[s]==v))) for k,v in LABELS.items()}
                                    for rule,m in masks.items()}
    for model,base in scores.items():
        V,T=labels[~vt],labels[vt]
        bv,bt=base[~vt],base[vt]
        baseline_tests=ndcg(bt,T)
        base_cut=cutoff(bv,V)
        baseline_val=ndcg(bv,V).mean()
        scale=np.std(bv[V>=0])
        methods={"frozen":base}
        for rule,f in masks.items():
            for strength in (.5,1.):
                methods[f"{rule}:{strength:g}"]=base-f*scale*strength
            methods[f"{rule}:veto"]=np.where(f,-1e6,base)
        out={}
        for name,s in methods.items():
            v,t=s[~vt],s[vt]
            threshold=cutoff(v,V)
            x={"val_gate":gates(v,V,threshold),"threshold":threshold,
               "val_ndcg10":float(ndcg(v,V).mean()),
               "test_gate":gates(t,T,threshold),"test_matched_95":gates(t,T,cutoff(t,T)),
               "test_ndcg10":record({"ndcg10":ndcg(t,T)},
                                    {"ndcg10":baseline_tests})["ndcg10"],
               "paired_test_irrelevant":gate_paired(t,bt,T,threshold,base_cut)["irrelevant_pass"]}
            out[name]=x
        eligible=[k for k,v in out.items() if v["val_ndcg10"]>=baseline_val-.0025]
        best=min(eligible,key=lambda k:(out[k]["val_gate"]["irrelevant_passed"],k!="frozen"))
        main["models"][model]={"chosen":best,"variants":out}
    o.out.parent.mkdir(parents=True,exist_ok=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(main,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/wands_transfer/results.json"))
    p.add_argument("--models",nargs="+",choices=("bm25","e5"),default=("bm25",))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
