"""Check strict one-row local-edit opportunity on held-out ESCI queries."""
import argparse
from collections import Counter
import json
from pathlib import Path

from run import raw_vectors, stable_top, unit
from token_two_sided_eligibility import esci_inputs
from verifier_cache import TOKENS, assets, run as rerank


def run(o):
    from tokenizers import Tokenizer

    o.model="e5"
    cfg=json.loads(Path("models.json").read_text())["e5"]
    q,titles,docs,truth,groups=esci_inputs(o,cfg)
    folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
    qtok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    qtok.enable_truncation(max_length=128)
    qtok.enable_padding(pad_id=qtok.token_to_id("[PAD]"),pad_token="[PAD]")
    test=sorted(groups["test"])
    v=unit(raw_vectors(str(folder/"model.onnx"),qtok,cfg,[q[i] for i in test],o.threads))
    model,path=assets(o.cache)
    tk=Tokenizer.from_file(str(path))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    totals=Counter()
    cases=[]
    for i,s in zip(test,v@docs.T):
        order=stable_top(s,500)
        y=truth[i]
        if not any(y.get(int(j))==0 for j in order[:10]):
            continue
        totals["enriched_queries"]+=1
        p=[(q[i],titles[j]) for j in order]
        logits,_=rerank(p,model,path,o.threads,want_hidden=False)
        h=stable_top(logits,11)
        bad=[int(j) for j in h[:10] if y.get(int(order[j]))==0]
        totals["judged_head_slots"]+=sum(y.get(int(order[j]),-1)>=0 for j in h[:10])
        if not bad:
            continue
        totals["eligible_targets"]+=1
        j=bad[-1]
        gap=float(logits[j]-logits[h[10]])
        token_sets=[set(row.ids) for row in tk.encode_batch(p)]
        other=set().union(*(row for k,row in enumerate(token_sets) if k!=j))
        unique=token_sets[j]-set(tk.encode(q[i]).ids)-other
        totals["has_exclusive_row"]+=int(bool(unique))
        for cap in (.10,.30,1.):
            totals[f"gap_le_{cap:.2f}"]+=int(gap<=cap)
            totals[f"exclusive_gap_le_{cap:.2f}"]+=int(bool(unique) and gap<=cap)
        cases.append({"rank":next(k for k,p in enumerate(h,1) if p==j),"gap":gap,"exclusive_rows":len(unique)})
    result={"heldout_queries":len(test),"counts":dict(totals),"cases":cases,
            "scope":"Repeat the WANDS pre-edit opportunity census on the fixed ESCI official-test slice and sampled catalog. Use only known Irrelevant labels. Rule and cutoffs fixed; no weights are fit."}
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(result["counts"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-reranker-opportunity.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
