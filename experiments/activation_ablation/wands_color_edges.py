"""Transfer the MiniLM query-token attention edge test from numbers to natural colors."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from attention_edges import block_edges
from natural_token import stats
from run import graph_run
from verifier_cache import assets, TOKENS
from wands_transfer import colors, attribute_colors, data


def tokens(s):
    return set(re.findall(r"\w+",s.casefold()))-colors(s)


def anchor(q,item,tk,color):
    enc=tk.encode(q,item)
    choices=[];neigh=[]
    for j,(a,b) in enumerate(enc.offsets):
        if enc.type_ids[j]!=0 or enc.special_tokens_mask[j]:
            continue
        key=q[a:b]
        if colors(key)==color:
            choices.append(j)
        else:
            neigh.append(j)
    if len(choices)==1 and neigh:
        c=choices[0]
        return c,min(neigh,key=lambda j:(abs(j-c),j))


def find(Q,D,M,R,tk,strict):
    col=[attribute_colors(s)[0] for s in M]
    title_cols=list(map(colors,D))
    title_words=list(map(tokens,D))
    out={}
    for i,q in enumerate(Q):
        want=colors(q)
        if len(want)!=1:
            continue
        a=[j for j,y in R[i].items() if y==3 and col[j]==want and (not strict or title_cols[j]==want)]
        b=[j for j,y in R[i].items() if y<3 and len(col[j])==1 and col[j]!=want
           and (not strict or title_cols[j]==col[j])]
        choices=[]
        for x in a:
            for y in b:
                jac=len(title_words[x]&title_words[y])/max(1,len(title_words[x]|title_words[y]))
                if jac<.35:
                    continue
                pick=anchor(q,D[x],tk,want)
                pick2=anchor(q,D[y],tk,want)
                if pick is None or pick2 is None:
                    continue
                h=hashlib.sha256((D[x]+"\0"+D[y]).encode()).digest()
                choices.append((-jac,h,x,y,pick,pick2))
        if choices:
            _,_,x,y,p1,p2=min(choices)
            out[i]=(q,D[x],D[y],p1,p2,R[i][y])
    return out


def run(o):
    import onnx
    Q,D,M,R,_,_=data(o.cache)
    model,p=assets(o.cache)
    tk=Tokenizer.from_file(str(p))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    spec=json.loads(o.recipe.read_text())["groups"]["head"]
    choose={k:spec[k]["units"] for k in ("contrast","static","norm_band_0","norm_band_1")}
    choose["all"]=list(range(12))
    A=onnx.load(str(model));E=onnx.load(str(model));block_edges(E,5)
    out={"queries":len(Q),"strata":{}}
    for strict in (False,True):
        match=find(Q,D,M,R,tk,strict)
        label="both_colors_visible_in_titles" if strict else "explicit_metadata_pair"
        if not match:
            out["strata"][label]={"matched":0}
            continue
        pairs=[];pos=[];ctl=[];y=[]
        for values in match.values():
            q,a,b,p1,p2,yy=values
            pairs.extend([(q,a),(q,b)]);pos.extend([p1[0],p2[0]]);ctl.extend([p1[1],p2[1]]);y.append(yy)
        base=graph_run(A,p,pairs,o.threads)[0]
        r={}
        for name,H in choose.items():
            token=graph_run(E,p,pairs,o.threads,edge_positions=np.asarray(pos),edge_heads=H)[0]
            near=graph_run(E,p,pairs,o.threads,edge_positions=np.asarray(ctl),edge_heads=H)[0]
            r[name]={"query_color_edge":stats(token),"neighbor_control":stats(near),
                     "paired_gap_change":stats(token-base),"heads":H}
        out["strata"][label]={"matched":len(match),"pair_counts":{str(k):y.count(k) for k in (0,2)},
                              "baseline":stats(base),"variants":r}
        print(label,len(match),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/wands-color-edges.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
