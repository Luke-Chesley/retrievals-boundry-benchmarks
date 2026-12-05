"""Measure whether alternate retrievers even surface the preselected useful misses."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from token_two_sided_eligibility import esci_inputs


def run(o):
    configs=json.loads(Path("models.json").read_text())
    models=("e5","bge","minilm")
    order={}
    for m in models:
        profile=configs[m]
        q,titles,_,truth,groups=esci_inputs(argparse.Namespace(cache=o.cache,model=m,threads=o.threads),profile)
        key=hashlib.sha256(json.dumps([profile,q,titles],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
        order[m]=np.load(o.cache/f"complementary-{key}.npy",allow_pickle=False)
    tests=sorted(groups["test"])
    results={}
    for primary in models:
        ref="esci-reranker-wide-admission"+("" if primary=="e5" else "-"+primary)+".json"
        cases=iter(json.loads((o.evidence/ref).read_text())["cases"])
        picked=[]
        for qi in tests:
            rules=truth[qi]
            one=order[primary][qi]
            even=sum(rules.get(int(j))==3 for j in one[500:])
            if not even:
                continue
            row=next(cases)
            if row["number_of_judged_exact_misses"]!=even:
                raise ValueError("Cached ranks do not match the frozen admission cohort")
            for hit in row["head_opportunities"]:
                if hit["net_known_exact"]<=0 and hit["net_known_irrelevant"]>=0:
                    continue
                pos=hit["retrieval_rank"]
                j=one[pos-1]
                if rules.get(int(j))!=3:
                    raise ValueError("The reconstructed oracle position is not a judged Exact")
                appeared={}
                for alt in models:
                    if alt==primary:
                        continue
                    match=np.flatnonzero(order[alt][qi]==j)
                    appeared[alt]=int(match[0])+1 if len(match) else None
                picked.append({"original_retrieval_rank":pos,"oracle_reranker_rank":hit["reranked_rank"],"alternate_ranks":appeared})
        assert next(cases,None) is None
        at={alt:{str(k):sum((r["alternate_ranks"][alt] or 2001)<=k for r in picked)
                 for k in (10,25,50,100,250,500,1000,2000)} for alt in models if alt!=primary}
        results[primary]={"positive_oracle_opportunities":len(picked),"counts_found_by_alternate_rank":at,"cases":picked}
    out={"scope":"For candidates already known to improve the head under counterfactual admission, record their retrieval rank from the other frozen encoders. A missing candidate in an alternate pool is a supply failure, independent of how it would rank later. This is an oracle diagnostic, not an inference-time gate.",
         "test_queries":len(tests),"results":results}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--evidence",type=Path,default=Path("experiments/single_result_edit"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-oracle-supply.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
