"""Block selected last-block CLS-to-token attention edges before Softmax."""
import argparse
import json
from pathlib import Path
import numpy as np

from run import graph_run
from token_patch import positions_and_pairs, stats
from verifier_cache import assets


def block_edges(m,layer):
    from onnx import helper,TensorProto
    prefix=f"/bert/encoder/layer.{layer}/attention/self/Softmax"
    i=next(i for i,n in enumerate(m.graph.node) if n.name==prefix)
    soft=m.graph.node[i]
    old=soft.input[0]
    soft.input[0]="ablation_masked_attention_logits"
    m.graph.input.extend([
        helper.make_tensor_value_info("ablation_edge_indices",TensorProto.INT64,[None,4]),
        helper.make_tensor_value_info("ablation_edge_logits",TensorProto.FLOAT,[None]),
    ])
    m.graph.node.insert(i,helper.make_node("ScatterND",
        [old,"ablation_edge_indices","ablation_edge_logits"],["ablation_masked_attention_logits"]))


def go(o):
    import onnx
    ckpt,tk=assets(o.cache)
    recipe=json.loads(o.recipe.read_text())["groups"]["head"]
    heads={k:recipe[k]["units"] for k in ("contrast","static","norm_band_0","norm_band_1")}
    heads["all"]=list(range(12))
    base=onnx.load(str(ckpt)); changed=onnx.load(str(ckpt));block_edges(changed,o.layer)
    out={"layer":o.layer,"results":{}}
    for side in ("query","item"):
        pairs,pos,ctl,dom=positions_and_pairs(tk,side)
        a,_=graph_run(base,tk,pairs,o.threads)
        empty,_=graph_run(changed,tk,pairs,o.threads,edge_positions=pos,edge_heads=[])
        if np.max(abs(a-empty))>.02:
            raise AssertionError("An empty edge mask modified logits")
        models={"intact":stats(a,a,dom)}
        for k,hs in heads.items():
            x,_=graph_run(changed,tk,pairs,o.threads,edge_positions=pos,edge_heads=hs)
            y,_=graph_run(changed,tk,pairs,o.threads,edge_positions=ctl,edge_heads=hs)
            models[k]={"token_edge":stats(x,a,dom),"neighbor_edge":stats(y,a,dom),"heads":hs}
            print(side,k,flush=True)
        out["results"][side]=models
    o.out.parent.mkdir(exist_ok=True,parents=True)
    f=o.out.with_suffix(".partial.json");f.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");f.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/attention-edges.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--layer",type=int,default=5)
    go(p.parse_args())
