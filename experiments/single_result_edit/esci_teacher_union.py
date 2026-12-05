"""Merge two fit-only head teacher screens without averaging their scores."""
import argparse
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def merge(a,b):
    assert (a["retriever"],a["index_bits"],a["fit_queries"])==(b["retriever"],b["index_bits"],b["fit_queries"])
    assert len(a["cases"])==len(b["cases"])
    cases=[]
    common=only_left=only_right=0
    for x,y in zip(a["cases"],b["cases"]):
        if x["exact_misses"]!=y["exact_misses"]:
            raise ValueError("Teacher query order does not match")
        p,r=set(x["useful_original_ranks"]),set(y["useful_original_ranks"])
        common+=len(p&r); only_left+=len(p-r); only_right+=len(r-p)
        cases.append({"exact_misses":x["exact_misses"],"useful_original_ranks":sorted(p|r)})
    return {"retriever":a["retriever"],"index_bits":a["index_bits"],"fit_queries":a["fit_queries"],
            "scope":"A known Exact miss in the fit split qualifies if it improves the served head under either independent cross-encoder's paired admission replay.",
            "cross_encoder_batching":"Separate shared score maps for each teacher; merge by item rank within each fit query.",
            "overlap":{"both":common,"left_only":only_left,"right_only":only_right},
            "counts":{"known_exact_gain":common+only_left+only_right,
                      "queries_with_a_positive_head_target":sum(bool(c["useful_original_ranks"]) for c in cases)},
            "cases":cases}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left",type=Path,required=True)
    p.add_argument("--right",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    o=p.parse_args()
    result=merge(read(o.left),read(o.right))
    result["sources"]=[o.left.name,o.right.name]
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(result["overlap"]),flush=True)
