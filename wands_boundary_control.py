"""Audit who entered/exited and replay count-matched controls without using labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from benchmark import BM25
from semantic_relevance import record
from wands_boundary import boundary_swap, metrics, POOL, SERVE
from wands_transfer import attribute_colors, colors, data, held_out, wands_embeddings


def run(o):
    Q,D,M,rel,_,_=data(o.cache)
    core=[attribute_colors(m)[0] for m in M]
    # Chosen solely by the already logged validation run; the held-out
    # diagnostic reuses its admissions, outgoing positions, and query cohort.
    cap=25 if o.model=="bm25" else 50
    test=[i for i,q in enumerate(Q) if held_out(q) and len(colors(q))==1]
    assert test
    d={k:[] for k in ("frozen","metadata","nearest_slice","random_slice")}
    outcomes={k:{z:Counter() for z in ("add","drop")} for k in list(d)[1:]}
    affected=Counter()
    r=np.random.default_rng(809)
    q=[Q[i] for i in test]
    if o.model=="bm25":
        score_matrix=BM25(D)(q)
    else:
        qv,dv=wands_embeddings(o.cache,q,D,o.threads)
        score_matrix=qv@dv.T
    for i,s in zip(test,score_matrix):
        color=colors(Q[i])
        rank=np.argsort(-s,kind="stable")[:POOL]
        base=rank[:SERVE]
        positive=np.array([x==color for x in core]); negative=np.array([len(x)==1 and x!=color for x in core])
        v,n=boundary_swap(rank,s,positive,negative,cap,SERVE,relative_span=o.model=="e5")
        at=np.flatnonzero(v!=base)
        added=rank[SERVE:]
        d["frozen"].append(metrics(base,rel[i]))
        controls={"metadata":v}
        if len(at):
            near=base.copy()
            near[at]=added[:len(at)]
            controls["nearest_slice"]=near
            # Independent fixed seed and same safety eligibility as the actual swaps.
            span=s[rank[0]]-s[rank[-1]] if o.model=="e5" else s[rank[0]]
            lower_cut=s[base[at]].max()-.25*span
            viable=added[s[added]>=lower_cut]
            if len(viable)<len(at):
                raise ValueError("Matched score-loss control is infeasible")
            rand=base.copy()
            rand[at]=r.choice(viable,size=len(at),replace=False)
            controls["random_slice"]=rand
        else:
            controls.update(nearest_slice=base,random_slice=base)
        for k,a in controls.items():
            d[k].append(metrics(a,rel[i]))
            exact_delta=0
            for dir_,seq in (("add",a[at]),("drop",base[at])):
                yy=[str(rel[i].get(int(j),"unjudged")) for j in seq]
                outcomes[k][dir_].update(yy)
                exact_delta+=yy.count("3")*(1 if dir_=="add" else -1)
            affected[(k,"exact_gain")]+=exact_delta>0
            affected[(k,"exact_loss")]+=exact_delta<0
    names=("exact_recall500","partial_recall500","judgment_coverage","irrelevant_count","unjudged_count")
    cov=lambda a:dict(zip(names,np.asarray(a).T))
    baseline=cov(d["frozen"])
    result={"model":o.model,"queries":len(test),"variants":{k:record(cov(v),baseline) for k,v in d.items()},
            "pair_counts":outcomes,"exact_changed_queries":{k:{m:affected[k,m]
            for m in ("exact_gain","exact_loss")} for k in outcomes}}
    o.out.parent.mkdir(parents=True,exist_ok=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("bm25","e5"),default="bm25")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/wands_transfer/boundary-control.json"))
    run(p.parse_args())
