"""Compare promoting scoped positive attribute evidence with metadata concatenation."""
import argparse
import json
from pathlib import Path
import numpy as np

from benchmark import BM25
from semantic_relevance import record
from wands_transfer import attribute_colors, colors, data, held_out, ndcg


def scoped_match(qc,known):
    return len(qc)==1 and len(known)==1 and not qc.isdisjoint(known)


def compact_fraction(scores,labels,y,cut=10):
    order=np.argsort(-np.where(labels>=0,scores,-np.inf),axis=1,kind="stable")[:,:cut]
    yhat=np.take_along_axis(labels,order,1)
    ideal=np.minimum(cut,(labels==y).sum(1))
    return np.divide((yhat==y).sum(1),ideal,out=np.zeros(len(yhat)),where=ideal>0)


def row_z(a,valid):
    n=valid.sum(1,keepdims=True)
    mu=np.divide(np.where(valid,a,0).sum(1,keepdims=True),n)
    centered=np.where(valid,a-mu,0)
    std=np.sqrt((centered**2).sum(1,keepdims=True)/n)
    return np.divide(centered,np.maximum(std,1e-5))


def main(p):
    queries,titles,M,rels,_,_=data(p.cache)
    # No query_class or category answers. Use only fixed product-side field values.
    meta=[attribute_colors(x) for x in M]
    simple=[a+" "+" ".join(sorted(m)) for a,(_,m) in zip(titles,meta)]
    title=BM25(titles)
    concat=BM25(simple)
    a=np.array([i for i,r in enumerate(rels) if r])
    m=max(map(len,rels))
    lab=np.full((len(a),m),-1,np.int8)
    base=np.zeros(lab.shape,np.float32)
    stuffed=np.zeros_like(base)
    flags={k:np.zeros(lab.shape,bool) for k in ("title","core","expanded","expanded_only")}
    for start in range(0,len(a),32):
        block=a[start:start+32]
        qq=[queries[i] for i in block]
        bb,cc=title(qq),concat(qq)
        for local,orig in enumerate(block):
            pos=start+local
            qc=colors(queries[orig])
            for j,(d,y) in enumerate(sorted(rels[orig].items())):
                lab[pos,j]=y
                base[pos,j]=bb[local,d]
                stuffed[pos,j]=cc[local,d]
                if len(qc)!=1:
                    continue
                title_match=scoped_match(qc,colors(titles[d]))
                core,expanded=meta[d]
                flags["title"][pos,j]=title_match
                flags["core"][pos,j]=scoped_match(qc,core)
                flags["expanded"][pos,j]=scoped_match(qc,expanded)
                flags["expanded_only"][pos,j]=scoped_match(qc,expanded) and not title_match
    joint=row_z(base,lab>=0)
    methods={"title_bm25":base,"metadata_concatenation":stuffed}
    for k,f in flags.items():
        for strength in (.1,.25,.5,1.):
            methods[f"{k}:{strength:g}"]=joint+strength*f
    test=np.asarray([held_out(queries[i]) for i in a])
    val=~test
    Y,T=lab[val],lab[test]
    # Keep per-query paired intervals even where the intervention is rare.
    def metrics(s,y):
        return {"ndcg10":ndcg(s,y),"exact_top10_capacity":compact_fraction(s,y,3)}
    base_tests=metrics(base[test],T)
    out={}
    for k,s in methods.items():
        v,t=s[val],s[test]
        out[k]={"val_ndcg10":float(ndcg(v,Y).mean()),"test":record(metrics(t,T),base_tests)}
    winner=max(out,key=lambda k:(out[k]["val_ndcg10"],k=="title_bm25"))
    query_has_color=np.array([len(colors(queries[i]))==1 for i in a])
    sl=test&query_has_color
    masked={k:record(metrics(s[sl],lab[sl]),metrics(base[sl],lab[sl])) for k,s in methods.items()}
    result={"queries":{"validation":int(val.sum()),"test":int(test.sum()),"test_one_color":int(sl.sum())},
            "chosen":winner,"variants":out,"one_color_test_slice":masked,
            "changed_order_queries":{k:int(np.sum(np.any(np.argsort(-np.where(lab>=0,s,-np.inf),axis=1,kind="stable")[:,:10]
              != np.argsort(-np.where(lab>=0,base,-np.inf),axis=1,kind="stable")[:,:10],axis=1)&test)) for k,s in methods.items()}}
    p.out.parent.mkdir(parents=True,exist_ok=True)
    temp=p.out.with_suffix(".partial.json");temp.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");temp.replace(p.out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/wands_transfer/positive-evidence.json"))
    main(p.parse_args())
