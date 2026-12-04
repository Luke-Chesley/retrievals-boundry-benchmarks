"""Construct counterbalanced color queries from matched authentic product titles."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from attention_edges import block_edges
from edge_gain import bias_graph
from natural_token import stats
from run import graph_run
from verifier_cache import assets, TOKENS
from wands_color_edges import anchor
from wands_transfer import attribute_colors, colors, data


def candidates(cache,D,M,tok,cap):
    with (cache/"wands"/"product.csv").open(newline="",encoding="utf-8") as f:
        tags=[r["product_class"] for r in sorted(csv.DictReader(f,delimiter="\t"),key=lambda z:int(z["product_id"]))]
    buckets=defaultdict(dict)
    for i,title in enumerate(D):
        tc=colors(title)
        known,_=attribute_colors(M[i])
        if len(tc)!=1 or tc!=known or not tags[i].strip():
            continue
        words=[w for w in re.findall(r"\w+",title.casefold()) if not colors(w)]
        if len(words)<3:
            continue
        tag=" ".join(tags[i].casefold().split())
        key=tag," ".join(words)
        c=next(iter(tc))
        buckets[key].setdefault(c,title)
    by_class=defaultdict(list)
    for (k,w),docs in buckets.items():
        for c,d in itertools.combinations(sorted(docs),2):
            by_class[k].append((c,d,docs[c],docs[d],w))
    # Use identical non-color title tokens and unique product classes first.
    # No model scores, current causal results, or WANDS search judgments used for selection.
    picked=[]
    def fingerprint(v):
        return hashlib.sha256("\0".join(v).encode()).digest()
    for group,data in sorted(by_class.items(),key=lambda kv:fingerprint((kv[0],))):
        selected=[]
        for a,b,da,db,w in sorted(data,key=fingerprint):
            qa=f"{a} {group}";qb=f"{b} {group}"
            ex=[(qa,da),(qa,db),(qb,db),(qb,da)]
            p=[anchor(q,d,tok,colors(q)) for q,d in ex]
            if None not in p:
                selected.append((ex,p,group))
            if len(selected)>=2:
                break
        picked.extend(selected)
        if len(picked)>=cap:
            break
    return picked[:cap],len(buckets)


def grouped_stats(z,r,group):
    perpair=(z-r)[0::2]-(z-r)[1::2]
    # Balanced orientations and product class cluster bootstrap.
    names=sorted(set(group))
    by=np.array([perpair[np.asarray(group)==k].mean() for k in names])
    boot=np.random.default_rng(77).integers(0,len(by),(1500,len(by)))
    return {"n":len(perpair),"classes":len(names),"gap":float(np.mean(by)),
            "ci":[float(x) for x in np.quantile(by[boot].mean(1),[.025,.975])]}


def run(o):
    import onnx
    Q,D,M,R,_,_=data(o.cache)
    source,tkpath=assets(o.cache)
    tokenizer=Tokenizer.from_file(str(tkpath));tokenizer.enable_truncation(max_length=TOKENS,strategy="longest_first")
    matched,buckets=candidates(o.cache,D,M,tokenizer,o.cap)
    out={"matched_product_pairs":len(matched),"matched_title_buckets":buckets,"variants":{}}
    if matched:
        items=[p for x,_,_ in matched for p in x]
        group=[g for _,_,g in matched for i in range(2)]
        pos=np.array([a for _,pp,_ in matched for a,b in pp])
        ctl=np.array([b for _,pp,_ in matched for a,b in pp])
        A=onnx.load(str(source));E=onnx.load(str(source));B=onnx.load(str(source))
        block_edges(E,5);bias_graph(B)
        z=graph_run(A,tkpath,items,o.threads)[0]
        out["frozen"]=stats(z)
        h=json.loads(o.recipe.read_text())["groups"]["head"]
        choices={"selected":h["contrast"]["units"],"norm_control":h["norm_band_0"]["units"],
                 "all":list(range(12))}
        for name,hs in choices.items():
            no=graph_run(E,tkpath,items,o.threads,edge_positions=pos,edge_heads=hs)[0]
            near=graph_run(E,tkpath,items,o.threads,edge_positions=ctl,edge_heads=hs)[0]
            boost=graph_run(B,tkpath,items,o.threads,edge_positions=pos,edge_heads=hs,edge_bias=1.)[0]
            out["variants"][name]={"heads":hs,"color_edge_blocked":stats(no),"other_edge_blocked":stats(near),
                 "color_edge_boosted":stats(boost),"blocked_vs_original":grouped_stats(no,z,group),
                 "blocked_vs_control":grouped_stats(no,near,group),
                 "boosted_vs_original":grouped_stats(boost,z,group)}
            print(name,len(group),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/catalog-color.json"))
    p.add_argument("--cap",type=int,default=128)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
