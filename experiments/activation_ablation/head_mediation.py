"""Does a selected last-block head pair carry the layer-4 query-token effect?"""
import argparse
import json
from pathlib import Path
import numpy as np

from run import graph_run
from subspace import mask_projection
from token_patch import positions_and_pairs, edit, stats
from verifier_cache import assets


def go(o):
    import onnx
    ckpt,tok=assets(o.cache)
    spec=json.loads(o.recipe.read_text())["groups"]["head"]
    opts={"intact":[],**{k:spec[k]["units"] for k in ("contrast","static","norm_band_0","norm_band_1")}}
    out={}
    for side in ("query","item"):
        pairs,p,p_other,domains=positions_and_pairs(tok,side)
        swapped=np.arange(len(pairs))^1
        results={}
        for name,heads in opts.items():
            m=onnx.load(str(ckpt));t=onnx.load(str(ckpt))
            rows=np.array([h*32+i for h in heads for i in range(32)],np.int64)
            for model in (m,t):
                if heads:
                    mask_projection(model,5,"head",rows)
            edit(t,(4,),True)
            reference,h=graph_run(t,tok,pairs,o.threads,(4,),token_positions=p)
            _,neighbor=graph_run(t,tok,pairs,o.threads,(4,),token_positions=p_other)
            edit(m,(4,),False)
            patched=graph_run(m,tok,pairs,o.threads,token_positions=p,token_donor=h[4][swapped])[0]
            unchanged=graph_run(m,tok,pairs,o.threads,token_positions=p_other,
                                 token_donor=neighbor[4][swapped])[0]
            results[name]={"heads":heads,"baseline":stats(reference,reference,domains),
                           "target_token_patch":stats(patched,reference,domains),
                           "adjacent_control_patch":stats(unchanged,reference,domains)}
            print(side,name,flush=True)
        out[side]=results
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/head-mediation.json"))
    p.add_argument("--threads",type=int,default=2)
    go(p.parse_args())
