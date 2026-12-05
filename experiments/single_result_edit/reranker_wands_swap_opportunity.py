"""Count worthwhile swaps among verified repairs whose next entrant remains irrelevant."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from run import stable_top
from verifier_cache import TOKENS, assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def run(o):
    from tokenizers import Tokenizer

    root=Path(__file__).parent
    saved={k:iter(json.loads((root/f"wands-reranker-batch-{k}.json").read_text())["cases"])
           for k in ("repair","pair-keyed")}
    q,titles,_,label,_,_=data(o.cache)
    v,d=wands_embeddings(o.cache,q,titles,o.threads)
    held=[i for i,s in enumerate(q) if held_out(s)]
    model,tok=assets(o.cache)
    tk=Tokenizer.from_file(str(tok))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    cases=[]
    totals=Counter()
    for i,s in zip(held,v[held]@d.T):
        order=stable_top(s,500)
        if not any(label[i].get(int(j))==0 for j in order[:10]):
            continue
        pairs=[(q[i],titles[j]) for j in order]
        scores,_=rerank(pairs,model,tok,o.threads,want_hidden=False)
        h=stable_top(scores,11)
        bad=[int(j) for j in h[:10] if label[i].get(int(order[j]))==0]
        if not bad or float(scores[bad[-1]]-scores[h[10]])>.30:
            continue
        at=bad[-1]
        tokens=[set(item.ids) for item in tk.encode_batch(pairs)]
        item_only=tokens[at]-set(tk.encode(q[i]).ids)
        if not item_only:
            continue
        other=set().union(*(row for j,row in enumerate(tokens) if j!=at))
        unique=bool(item_only-other)
        rec=next(saved["repair" if unique else "pair-keyed"])
        assert rec["original_rank"]==int(np.flatnonzero(h==at)[0])+1
        if not any(r["after"]>10 and r["other_scores_changed"]==0 for r in rec["physical"]):
            continue
        totals["previous_physical_repairs"]+=1
        if unique:
            base,_=rerank(pairs,model,tok,o.threads,want_hidden=False,isolate_indices=(at,))
        else:
            base=scores
        rank=stable_top(base,500)
        y=label[i]
        if y.get(int(order[rank[10]]))!=0:
            continue
        totals["untouched_replacement_is_irrelevant"]+=1
        result={"protocol":"exclusive" if unique else "pair_keyed","closest_known_exact":None,
                "closest_known_partial":None}
        for grade,k in ((3,"exact"),(2,"partial")):
            for j,p in enumerate(rank[11:],12):
                if y.get(int(order[p]))!=grade:
                    continue
                delta=float(base[rank[10]]-base[p])
                result["closest_known_"+k]={"baseline_rank":j,"required_margin":delta}
                totals["with_known_"+k+"_in_top500"]+=1
                if j<=100:
                    totals["with_known_"+k+"_in_top100"]+=1
                break
        cases.append(result)
    assert all(next(it,None) is None for it in saved.values())
    out={"totals":dict(totals),"cases":cases,
         "scope":"Opportunity only, no new weights. Replay each previous eligibility rule. When its unedited matched #11 is judged Irrelevant, identify the nearest judged Exact and Partial outside the head and the score gain needed to outrank #11 after the original error is demoted. Unjudged candidates are not assigned labels."}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-swap-opportunity.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
