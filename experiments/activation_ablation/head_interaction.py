"""Separate the two discovered heads and measure their interaction."""
import argparse
import json
from pathlib import Path
import numpy as np

from attention_edges import block_edges
from edge_gain import bias_graph
from natural_token import stats
from run import graph_run
from token_patch import positions_and_pairs
from verifier_cache import assets


def run(o):
    import onnx
    a,tk=assets(o.cache)
    pairs,p,_,layout=positions_and_pairs(tk,"query")
    a0=onnx.load(str(a));a1=onnx.load(str(a));a2=onnx.load(str(a))
    block_edges(a1,5);bias_graph(a2)
    z=graph_run(a0,tk,pairs,o.threads)[0]
    base={k:stats(z[np.repeat(layout==k,2)]) for k in ("shopping","support")}
    trials={}
    for name,G,b in (("block",a1,-1e4),("boost",a2,1.)):
        by={}
        for h in ((7,),(1,),(7,1)):
            by[h]=graph_run(G,tk,pairs,o.threads,edge_positions=p,edge_heads=h,edge_bias=b)[0]
        residual=by[7,1]-by[7,]-by[1,]+z
        report={}
        for k in base:
            m=np.repeat(layout==k,2)
            a={"+".join(map(str,h)):stats(v[m]-z[m]) for h,v in by.items()}
            report[k]={"paired_gaps":a,"non_additive_gap":stats(residual[m])}
        trials[name]=report
    o.out.parent.mkdir(exist_ok=True,parents=True)
    out={"intact":base,"tests":trials}
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/head-interaction.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
