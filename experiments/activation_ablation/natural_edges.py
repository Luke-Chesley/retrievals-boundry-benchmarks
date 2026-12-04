"""Replay the final query-number attention edge on disjoint natural titles."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from attention_edges import block_edges
from natural_token import collect, stats
from run import graph_run
from semantic_relevance import sample
from verifier_cache import assets, TOKENS


def link(rows,tok):
    pairs=[]; choice=[]; adjacent=[]; cls=[]
    for _,a,b,ip,_,y in rows:
        enc=tok.encode(a[0],a[1])
        need=enc.ids[ip]
        pos=[j for j in range(len(enc.ids)) if enc.ids[j]==need
             and enc.type_ids[j]==0 and not enc.special_tokens_mask[j]]
        if len(pos)!=1:
            continue
        other=[k for k,n in enumerate(enc.type_ids) if n==0 and not enc.special_tokens_mask[k] and k!=pos[0]]
        if not other:
            continue
        k=min(other,key=lambda j:(abs(j-pos[0]),j))
        pairs.extend([a,b]); choice.extend(pos*2); adjacent.extend([k,k]); cls.append(y)
    return pairs,np.asarray(choice),np.asarray(adjacent),cls


def run(o):
    import onnx
    m,p=assets(o.cache)
    A=onnx.load(str(m));E=onnx.load(str(m));block_edges(E,5)
    tok=Tokenizer.from_file(str(p));tok.enable_truncation(max_length=TOKENS,strategy="longest_first")
    P,docs,_=sample(o.cache,320,150,o.test_n,test_offset=o.offset)
    matched=collect(P["test"],docs,p,"numeric")
    spec=json.loads(o.recipe.read_text())["groups"]["head"]
    heads={key:spec[key]["units"] for key in ("contrast","static","norm_band_0","norm_band_1")}
    heads["all"]=list(range(12))
    out={"offset":o.offset,"queries":len(P["test"]["titles"]),"groups":{},
         "eligible_before_query_number_check":{k:len(v) for k,v in matched.items()}}
    for key,R in matched.items():
        pairs,edge,neighbor,y=link(R,tok)
        out["groups"][key]={"pairs":len(y),"label_counts":{str(k):y.count(k) for k in (0,1,2)}}
        if not y:
            continue
        orig,_=graph_run(A,p,pairs,o.threads)
        z={"frozen":stats(orig)}
        for k,hs in heads.items():
            a,_=graph_run(E,p,pairs,o.threads,edge_positions=edge,edge_heads=hs)
            b,_=graph_run(E,p,pairs,o.threads,edge_positions=neighbor,edge_heads=hs)
            z[k]={"heads":hs,"target":stats(a),"control":stats(b),
                  "target_minus_control_gap":stats(a-b),"target_minus_intact_gap":stats(a-orig)}
        out["groups"][key]["variants"]=z
        print(key,len(y),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/natural-edges.json"))
    p.add_argument("--offset",type=int,default=1650)
    p.add_argument("--test-n",type=int,default=2000)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
