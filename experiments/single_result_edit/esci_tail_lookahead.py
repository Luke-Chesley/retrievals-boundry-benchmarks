"""Score a few unlabeled reserve candidates before the fixed top-500 handoff."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from esci_complementary_tails import policies
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank


def run(o):
    cfg=json.loads(Path("models.json").read_text())
    order={}
    for name in ("e5","bge"):
        q,titles,_,truth,groups=esci_inputs(argparse.Namespace(cache=o.cache,model=name,threads=o.threads),cfg[name])
        key=hashlib.sha256(json.dumps([cfg[name],q,titles],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
        order[name]=np.load(o.cache/f"complementary-{key}.npy",allow_pickle=False)
    probe=sorted(np.random.default_rng(546).choice(groups["test"],min(o.queries,len(groups["test"])),replace=False))
    ckpt,tk=assets(o.cache)
    variants={label:Counter({k:0 for k in ("candidate_lists_changed","candidate_replacements","head_lists_changed",
        "known_exact_entered","known_exact_left","known_irrelevant_entered","known_irrelevant_left","unjudged_entered","unjudged_left")})
        for label in ("two_rrf_swaps","cross_encoder_lookahead")}
    extra_pairs=0
    for n,i in enumerate(probe,1):
        original,cheap_full=policies(i,order["e5"],order["bge"],"rrf",50,1000,max(2,o.reserve),1.)
        _,proposals=policies(i,order["e5"],order["bge"],"rrf",100,2000,o.reserve,1.)
        cheap=cheap_full[:2]
        if not proposals and not cheap:
            continue
        ids=sorted(set(original)|set(cheap)|set(proposals))
        extra_pairs+=len(ids)-500
        logits,_=rerank([(q[i],titles[j]) for j in ids],ckpt,tk,o.threads,want_hidden=False)
        by_doc=dict(zip(ids,map(float,logits)))
        def head(items):
            return sorted(items,key=lambda j:-by_doc[j])[:10]
        baseline=head(original)
        admitted=[j for j in sorted(proposals,key=lambda j:-by_doc[j]) if by_doc[j]>by_doc[baseline[-1]]][:2]
        for label,extra in (("two_rrf_swaps",cheap),("cross_encoder_lookahead",admitted)):
            if not extra:
                continue
            stats=variants[label]
            stats["candidate_lists_changed"]+=1
            stats["candidate_replacements"]+=len(extra)
            edited=head(original[:-len(extra)]+extra)
            gained=set(edited)-set(baseline)
            lost=set(baseline)-set(edited)
            stats["head_lists_changed"]+=bool(gained)
            for grade,key in ((3,"known_exact"),(0,"known_irrelevant"),(None,"unjudged")):
                stats[key+"_entered"]+=sum(truth[i].get(j)==grade for j in gained)
                stats[key+"_left"]+=sum(truth[i].get(j)==grade for j in lost)
        if n%8==0:
            print(f"Checked {n}/{len(probe)} test queries",flush=True)
    out={"scope":"Held-out E5 ESCI queries. BGE rank and E5 reserve position propose candidates without labels. The frozen cross-encoder scores the original set and a small reserve union once. A reserve item can only take one of the two bottom retrieval slots if it beats the old cross-encoder head cutoff. No model weight changes; this spends extra cross-encoder scores.",
         "sample_seed":546,"queries":len(probe),"max_lookahead_reserve":o.reserve,"total_extra_pairs_scored":extra_pairs,
         "variants":{name:dict(values) for name,values in variants.items()}}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-tail-lookahead.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--queries",type=int,default=64)
    p.add_argument("--reserve",type=int,choices=range(2,33),default=8)
    run(p.parse_args())
