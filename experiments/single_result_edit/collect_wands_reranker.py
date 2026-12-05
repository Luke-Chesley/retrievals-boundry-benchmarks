"""Combine the preselected WANDS float demotion trials without leaking query text."""
import argparse
from pathlib import Path
import json


def collect(folder):
    cases=[]
    for prefix,n,enriched in (("wands-reranker-float",8,False),("wands-reranker-enriched-float",4,True)):
        for i in range(n):
            path=folder/f"{prefix}-{i}.json"
            row=json.loads(path.read_text())
            if row["wands_prespecified_index"]!=i:
                raise ValueError(f"Wrong case in {path}")
            cases.append({**row,"wands_enriched_by_retrieval":enriched})
    return {"cases":cases,"unfiltered_hash_sample":8,"enriched_hash_sample":4,
            "scope":"Targets chosen before inspecting any weight. Quantized selection is frozen across float replay. Cohorts need not be mutually exclusive."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path(__file__).parent)
    p.add_argument("--promotion",action="store_true")
    a=p.parse_args()
    if a.promotion:
        base=[json.loads((a.folder/f"wands-reranker-promotion-{i}.json").read_text()) for i in range(4)]
        wide=[json.loads((a.folder/f"wands-reranker-promotion-wide-{i}.json").read_text()) for i in range(8)]
        out={"initial":base,"expanded":wide,"scope":"Same enriched WANDS cohort; promotion targets are preselected from the fixed reranker list. No weight searches are claimed on skipped cases."}
        (a.folder/"wands-reranker-promotion-census.json").write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    else:
        (a.folder/"wands-reranker-float-census.json").write_text(json.dumps(collect(a.folder),sort_keys=True,separators=(",",":"))+"\n")
