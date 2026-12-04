"""Physically zero selected heads' Q, K or V projections independently."""
import argparse
import json
from pathlib import Path
import numpy as np

from run import graph_run, pair_list
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from semantic_verifier import cutoff, unpack
from token_patch import positions_and_pairs, stats
from verifier_cache import assets


def mask_qkv(net,layer,heads,kind):
    from onnx.numpy_helper import from_array,to_array
    name=f"/bert/encoder/layer.{layer}/attention/self/{kind}/MatMul_quant"
    node=next(x for x in net.graph.node if x.name==name)
    p={x.name:x for x in net.graph.initializer}
    w,z=p[node.input[1]],p[node.input[3]]
    b=p[f"bert.encoder.layer.{layer}.attention.self.{kind}.bias"]
    old=to_array(w);a=old.copy();bias=to_array(b).copy();zeros=to_array(z)
    ids=np.array([head*32+j for head in heads for j in range(32)],np.int64)
    if old.shape!=(384,384) or bias.shape!=(384,):
        raise ValueError("Unknown attention projection shape")
    a[:,ids]=zeros.item() if zeros.size==1 else zeros[ids]
    bz=int(np.count_nonzero(bias[ids]));bias[ids]=0
    w.CopyFrom(from_array(a,w.name));b.CopyFrom(from_array(bias,b.name))
    return int(np.count_nonzero(a!=old))+bz


def run(o):
    import onnx
    orig,tokenizer=assets(o.cache)
    P,docs,_=sample(o.cache,320,150,400,test_offset=o.offset)
    vv,tt=[{k:v[:o.queries] for k,v in P[s].items()} for s in ("val","test")]
    Y,U=vv["labels"],tt["labels"]
    pp=[pair_list(B,docs)[0] for B in (vv,tt)]
    ap,_,_,domain=positions_and_pairs(tokenizer,"query")
    recipe=json.loads(o.recipe.read_text())["groups"]["head"]
    variants={"intact":([],None)}
    for name,k in (("selected","contrast"),("control","norm_band_0")):
        for part in ("query","key","value"):
            variants[f"{name}:{part}"]=(recipe[k]["units"],part)
    out={}
    for name,(heads,part) in variants.items():
        G=onnx.load(str(orig))
        n=mask_qkv(G,5,heads,part) if part else 0
        v,t=[unpack(graph_run(G,tokenizer,p,o.threads)[0],y) for p,y in zip(pp,(Y,U))]
        s=graph_run(G,tokenizer,ap,o.threads)[0]
        c=cutoff(v,Y)
        if name=="intact":
            base=t;floor=c;zs=s
        out[name]={"mask_type":part,"heads":heads,"changed_stored_values":n,"gate":gate(t,U,c),
                   "paired_gate":gate_paired(t,base,U,c,floor),
                   "ranking":record(query_metrics(t,U),query_metrics(base,U)),
                   "synthetic":stats(s,zs,domain)}
        print(name,flush=True)
    result={"test_queries":len(U),"offset":o.offset,"variants":out}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/qkv-ablation.json"))
    p.add_argument("--offset",type=int,default=3650)
    p.add_argument("--queries",type=int,default=32)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
