"""Use counterbalanced polarity pairs to check specificity beyond identifiers."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from attention_edges import block_edges
from edge_gain import bias_graph
from natural_token import stats
from run import graph_run
from verifier_cache import TOKENS, assets


SPECS=(
    ("keyboard","backlight","illuminated keys","unlit keys"),
    ("headphones","microphone","with boom mic","headphones only"),
    ("vacuum","bag","bagged vacuum cleaner","bagless vacuum cleaner"),
    ("jacket","hood","hooded jacket","collared jacket"),
    ("lamp","dimmer","dimmable lamp","fixed-brightness lamp"),
    ("desk","drawers","desk with storage","minimalist open-frame desk"),
    ("watch","gps","gps tracking watch","basic step counter watch"),
    ("speaker","battery","portable rechargeable speaker","wired mains-powered speaker"),
    ("watering can","sprayer","watering can with spray nozzle","watering can with open spout"),
    ("carpet cleaner","fragrance","scented carpet formula","unscented carpet formula"),
    ("mug","lid","travel mug with lid","open-top mug"),
    ("table","wheels","table with casters","static table on fixed legs"),
)


def fixture():
    pairs=[];tag=[];target=[];other=[]
    for item,feature,plus,minus in SPECS:
        for format_variant in (0,1):
            a=f"{item} with {feature}; {plus}" if format_variant==0 else f"{item}: {plus}"
            b=f"{item} without {feature}; {minus}" if format_variant==0 else f"{item}: {minus}"
            for positive in (True,False):
                modifier="with" if positive else "without"
                q=f"{item} {modifier} {feature}"
                pairs.extend([(q,a if positive else b),(q,b if positive else a)])
                tag.append(("asserted" if positive else "excluded",format_variant))
                target.extend([modifier]*2);other.extend([feature]*2)
    return pairs,np.asarray(tag),target,other


def find_index(tk,pairs,token):
    matches=[]
    for (q,d),want in zip(pairs,token):
        e=tk.encode(q,d)
        ix=[i for i,(a,b) in enumerate(e.offsets) if e.type_ids[i]==0 and not e.special_tokens_mask[i]
            and q[a:b]==want]
        matches.append(ix[0] if len(ix)==1 else -1)
    return np.asarray(matches)


def report(z,base,tag):
    o={}
    for k in ("asserted","excluded"):
        for f in ("0","1"):
            mask=tag[:,0]==k
            mask &= tag[:,1]==f
            mask=np.repeat(mask,2)
            o[f"{k}:{f}"]={"scores":stats(z[mask]),"paired_gap_change":stats((z-base)[mask])}
    return o


def run(o):
    import onnx
    p,tk=assets(o.cache)
    orig=onnx.load(str(p));block=onnx.load(str(p));boost=onnx.load(str(p))
    block_edges(block,5);bias_graph(boost)
    T=Tokenizer.from_file(str(tk));T.enable_truncation(max_length=TOKENS,strategy="longest_first")
    pairs,tag,operator,attribute=fixture()
    m=find_index(T,pairs,operator);n=find_index(T,pairs,attribute)
    visible=np.all(((m>=0)&(n>=0)).reshape(-1,2),axis=1)
    single_tokens_count=int(visible.sum())
    keep=np.repeat(visible,2)
    pairs=[p for p,k in zip(pairs,keep) if k]
    m,n,tag=m[keep],n[keep],tag[visible]
    z=graph_run(orig,tk,pairs,o.threads)[0]
    hh=json.loads(o.recipe.read_text())["groups"]["head"]
    H={"causal_heads":hh["contrast"]["units"],"norm_control":hh["norm_band_0"]["units"],
       "all_heads":list(range(12))}
    out={"templates":len(SPECS),"single_token_cases":single_tokens_count,"baseline":report(z,z,tag),"groups":{}}
    for name,ids in H.items():
        a={}
        for k,ix in (("operator",m),("attribute",n)):
            x=graph_run(block,tk,pairs,o.threads,edge_positions=ix,edge_heads=ids)[0]
            y=graph_run(boost,tk,pairs,o.threads,edge_positions=ix,edge_heads=ids,edge_bias=1.)[0]
            a[k]={"blocked":report(x,z,tag),"boosted":report(y,z,tag)}
        out["groups"][name]={"heads":ids,"tests":a}
        print(name,flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/negation.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
