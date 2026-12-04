"""Test single-token causal swaps on naturally occurring matched ESCI titles."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer

from run import graph_run
from token_patch import edit
from semantic_relevance import sample
from verifier_cache import assets, TOKENS


def collect(part,docs,tok,mode):
    token=Tokenizer.from_file(str(tok))
    token.enable_truncation(max_length=TOKENS,strategy="longest_first")
    picked={"exact_vs_bad":[],"exact_vs_substitute":[]}
    for i,q in enumerate(part["titles"]):
        order=np.flatnonzero(part["labels"][i]>=0)
        pairs=[(q,docs[part["idx"][i,j]]) for j in order]
        enc=token.encode_batch(pairs)
        keys={}
        for r,(ex,(_,name)) in enumerate(zip(enc,pairs)):
            ids=ex.ids
            for pos,(a,b) in enumerate(ex.offsets):
                if ex.type_ids[pos]!=1 or ex.special_tokens_mask[pos]:
                    continue
                number=bool(re.fullmatch(r"[0-9]+",name[a:b]))
                if mode=="numeric" and not number:
                    continue
                key=(pos,tuple(ids[:pos]),tuple(ids[pos+1:]))
                keys.setdefault(key,[]).append((r,ids[pos]))
        cand={k:[] for k in picked}
        for (pos,_,_),g in keys.items():
            for hi,a in g:
                if part["labels"][i,order[hi]]!=3:
                    continue
                for lo,b in g:
                    y=int(part["labels"][i,order[lo]])
                    if a==b or y not in (0,1,2):
                        continue
                    tag="exact_vs_substitute" if y==2 else "exact_vs_bad"
                    nearby=[p for p,z in enumerate(enc[hi].type_ids) if z==1
                            and not enc[hi].special_tokens_mask[p] and p!=pos]
                    if not nearby:
                        continue
                    peer=min(nearby,key=lambda j:(abs(j-pos),j))
                    signature=hashlib.sha256((pairs[hi][1]+"\0"+pairs[lo][1]).encode()).digest()
                    cand[tag].append((signature,pairs[hi],pairs[lo],pos,peer,y))
        for k,c in cand.items():
            if c:
                picked[k].append(min(c))
    return picked


def stats(score):
    diff=score[0::2]-score[1::2]
    i=np.random.default_rng(613).integers(0,len(diff),(1500,len(diff)))
    return {"n":len(diff),"gap":float(diff.mean()),
            "gap_ci":[float(v) for v in np.quantile(diff[i].mean(1),[.025,.975])],
            "above":float(np.mean(diff>0))}


def run(o):
    import onnx
    model,tk=assets(o.cache)
    P,docs,_=sample(o.cache,320,150,o.test_n,test_offset=o.offset)
    sets=collect(P["test"],docs,tk,o.token_mode)
    layers=(0,1,2,3)
    base_model=onnx.load(str(model));edit(base_model,layers,True)
    out={"match":o.token_mode,"candidate_counts":{k:len(v) for k,v in sets.items()},
         "test_offset":o.offset,"test_queries":len(P["test"]["titles"]),"groups":{}}
    for k,rows in sets.items():
        # Histograms and scores only. Never emit the original query or item text.
        if not rows:
            continue
        pairs=[row[i] for row in rows for i in (1,2)]
        pos=np.array([row[3] for row in rows for _ in range(2)])
        ctl=np.array([row[4] for row in rows for _ in range(2)])
        z,h=graph_run(base_model,tk,pairs,o.threads,layers,token_positions=pos)
        _,hc=graph_run(base_model,tk,pairs,o.threads,layers,token_positions=ctl)
        group={"n_bad_type":{str(y):sum(row[-1]==y for row in rows) for y in (0,1,2)},
               "baseline":stats(z),"layers":{}}
        sw=np.arange(len(pairs))^1
        for layer in layers:
            m=onnx.load(str(model));edit(m,(layer,),False)
            exact,_=graph_run(m,tk,pairs,o.threads,token_positions=pos,token_donor=h[layer])
            if np.max(np.abs(z-exact))>.02:
                raise ValueError("Self patch was not invariant")
            altered,_=graph_run(m,tk,pairs,o.threads,token_positions=pos,token_donor=h[layer][sw])
            other,_=graph_run(m,tk,pairs,o.threads,token_positions=ctl,token_donor=hc[layer][sw])
            group["layers"][str(layer)]={"changed_token":stats(altered),"adjacent_unchanged":stats(other),
                "paired_gap_change":stats(altered-z)}
        out["groups"][k]=group
        print(k,len(rows),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/natural-token.json"))
    p.add_argument("--offset",type=int,default=650)
    p.add_argument("--test-n",type=int,default=1000)
    p.add_argument("--token-mode",choices=("numeric","single"),default="numeric")
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
