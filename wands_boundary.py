"""Replay color-aware tail substitutions on full-catalog WANDS retrieval."""
import argparse
import json
from pathlib import Path
import numpy as np

from benchmark import BM25
from semantic_relevance import record
from wands_transfer import attribute_colors, colors, data, held_out, wands_embeddings

ANCHOR=250
SERVE=500
POOL=2000


def boundary_swap(rank,score,positive,negative,cap,limit,relative_span=False):
    """Change only the final slots, never recall more than cap new entries."""
    if not cap:
        return rank[:limit].copy(),0
    target=np.asarray(rank[:limit]).copy()
    entrants=rank[limit:]
    entrants=entrants[positive[entrants]][:cap]
    lo=max(0,ANCHOR)
    slots=np.arange(limit-1,lo-1,-1)
    # Replace only explicit contradictions with explicit confirmations.
    slots=slots[negative[target[slots]]][:len(entrants)]
    span=score[rank[0]]-score[rank[-1]] if relative_span else score[rank[0]]
    for j,d in zip(slots,entrants):
        if score[target[j]]-score[d]<=span*.25:
            target[j]=d
    return target,int(np.sum(~np.isin(target,rank[:limit])))


def metrics(pool,rel):
    labels=np.asarray([rel.get(i,-1) for i in pool])
    exact=sum(v==3 for v in rel.values())
    partial=sum(v==2 for v in rel.values())
    return ((labels==3).sum()/max(exact,1),(labels==2).sum()/max(partial,1),
            (labels>=0).mean(),(labels==0).sum(),(labels<0).sum())


def main(o):
    Q,D,M,R,_,_=data(o.cache)
    fields=[attribute_colors(row) for row in M]
    doc_pos={k:np.array([dc=={k} for dc,_ in fields]) for k in set().union(*map(colors,Q))}
    doc_neg={k:np.array([len(dc)==1 and k not in dc for dc,_ in fields]) for k in doc_pos}
    no=np.zeros(len(D),bool)
    if o.model=="bm25":
        bm=BM25(D)
        src=lambda a,b:bm(Q[a:b])
    else:
        qv,dv=wands_embeddings(o.cache,Q,D,o.threads)
        src=lambda a,b:qv[a:b]@dv.T
    test=np.array([held_out(q) for q in Q])
    color=np.array([len(colors(q))==1 for q in Q])
    configs=(0,5,10,25,50)
    out={k:[] for k in configs}
    swap={k:[] for k in configs}
    for at in range(0,len(Q),32):
        B=src(at,at+32)
        for i,s in enumerate(B,at):
            rank=np.argsort(-s,kind="stable")[:POOL]
            col=next(iter(colors(Q[i]))) if color[i] else None
            for k in configs:
                a,n=boundary_swap(rank,s,doc_pos.get(col,no),doc_neg.get(col,no),k,SERVE,relative_span=o.model=="e5")
                assert len(set(a))==SERVE and np.array_equal(a[:ANCHOR],rank[:ANCHOR])
                out[k].append(metrics(a,R[i]))
                swap[k].append(n)
    names=("judged_exact_recall500","judged_partial_recall500","judgment_coverage",
           "judged_irrelevant_count","unjudged_count")
    stack={k:np.asarray(v) for k,v in out.items()}
    base=stack[0]
    val=~test
    vexact={k:float(v[val,0].mean()) for k,v in stack.items()}
    feasible=[k for k in configs if stack[k][val,1].mean()>=base[val,1].mean()-.0025]
    best=max(feasible,key=lambda k:(vexact[k],-k))
    ans={"model":o.model,"selection":"improve validation judged Exact recall@500 under Partial recall guard (max -0.25 pp)",
         "selected":best,"queries":{"validation":int(val.sum()),"test":int(test.sum()),
                                     "test_color":int((test&color).sum())},
         "val_exact":vexact,"variants":{}}
    for k in configs:
        item={}
        for lab,s in (("test",test),("test_color",test&color)):
            get=lambda x:{name:x[s,i] for i,name in enumerate(names)}
            item[lab]=record(get(stack[k]),get(base))
            item[lab]["swaps"]=int(np.sum(np.asarray(swap[k])[s]))
            item[lab]["queries_affected"]=int(np.count_nonzero(np.asarray(swap[k])[s]))
        ans["variants"][k]=item
    o.out.parent.mkdir(parents=True,exist_ok=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(ans,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("bm25","e5"),default="bm25")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/wands_transfer/boundary.json"))
    main(p.parse_args())
