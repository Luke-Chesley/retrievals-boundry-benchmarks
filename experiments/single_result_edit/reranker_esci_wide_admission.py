"""Counterfactual head benefit of known Exact candidates from dense retrieval ranks 501–2000."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from run import raw_vectors, stable_top, unit
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank


def run(o):
    from tokenizers import Tokenizer

    cfg=json.loads(Path("models.json").read_text())[o.model]
    q,titles,docs,truth,groups=esci_inputs(o,cfg)
    folder=o.cache/"models"/(o.model+"-"+cfg["revision"][:8])
    qtok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    qtok.enable_truncation(max_length=128)
    qtok.enable_padding(pad_id=qtok.token_to_id("[PAD]"),pad_token="[PAD]")
    test=sorted(groups["test"])
    v=unit(raw_vectors(str(folder/"model.onnx"),qtok,cfg,[q[i] for i in test],o.threads))
    model,tok=assets(o.cache)
    totals=Counter()
    bands={k:Counter() for k in ("501-700","701-1000","1001-2000")}
    cases=[]
    for i,score in zip(test,v@docs.T):
        order=stable_top(score,2000)
        grades=truth[i]
        misses=[(r,int(j)) for r,j in enumerate(order[500:],501) if grades.get(int(j))==3]
        if not misses:
            continue
        totals["queries_with_judged_exact_miss"]+=1
        union=[*map(int,order[:500]),*(j for _,j in misses)]
        logits,_=rerank([(q[i],titles[j]) for j in union],model,tok,o.threads,want_hidden=False)
        base_ids=union[:500]
        base_rank=stable_top(logits[:500],10)
        already=sum(grades.get(base_ids[k])==3 for k in base_rank)
        no_bad=sum(grades.get(base_ids[k])==0 for k in base_rank)
        opportunity=[]
        for n,(r,j) in enumerate(misses,500):
            band="501-700" if r<=700 else ("701-1000" if r<=1000 else "1001-2000")
            bands[band]["judged_exact_candidates"]+=1
            totals["judged_exact_candidates"]+=1
            adjusted=np.concatenate((logits[:499],logits[n:n+1]))
            ids=[*base_ids[:499],j]
            rank=stable_top(adjusted,len(ids))
            at=int(np.flatnonzero(rank==499)[0])+1
            if at>10:
                continue
            bands[band]["admitted_to_frozen_reranker_head"]+=1
            totals["admitted_to_frozen_reranker_head"]+=1
            ex=sum(grades.get(ids[k])==3 for k in rank[:10])-already
            ir=sum(grades.get(ids[k])==0 for k in rank[:10])-no_bad
            totals["positive_exact_slot_changes"]+=int(ex>0)
            totals["negative_irrelevant_slot_changes"]+=int(ir<0)
            opportunity.append({"retrieval_rank":r,"reranked_rank":at,"net_known_exact":ex,"net_known_irrelevant":ir})
        if opportunity:
            totals["queries_with_reranker_head_opportunity"]+=1
        cases.append({"number_of_judged_exact_misses":len(misses),"head_opportunities":opportunity})
        if len(cases) % 10 == 0:
            print(f"Replayed {len(cases)} held-out queries with judged first-stage misses",flush=True)
    out={"heldout_queries":len(test),"totals":dict(totals),"retrieval_bands":{k:dict(v) for k,v in bands.items()},
         "scope":"Held-out ESCI with fixed sampled catalog. Every judged Exact at exact E5 ranks 501–2000 is injected one at a time for baseline position 500. Scores for the original list and all judged misses are computed once as a union and reused to match inference context. Counterfactual opportunity, no edited parameters and no claim about unknown labels.",
         "cases":cases}
    if o.model != "e5":
        out["retriever"]=o.model
        out["scope"]=out["scope"].replace("exact E5",f"exact {o.model}")
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps({"totals":out["totals"],"retrieval_bands":out["retrieval_bands"]}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-reranker-wide-admission.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--model",choices=("e5","bge","minilm"),default="e5")
    run(p.parse_args())
