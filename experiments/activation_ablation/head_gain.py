"""Try signed, reversible gain changes in the head pair found by ablation."""
import argparse
import json
from pathlib import Path

import numpy as np
from run import graph_run, pair_list
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets
from verifier_challenge import fixture


def apply_gain(model,ids,gain,layer=5):
    """Rescale a subset of concatenated head channels before output projection."""
    from onnx import helper,numpy_helper
    terminal=f"/bert/encoder/layer.{layer}/attention/self/Reshape_3_output_0"
    idx=next(i for i,n in enumerate(model.graph.node) if terminal in n.output)
    n=model.graph.node[idx]
    n.output[list(n.output).index(terminal)]="ablation_original_head_output"
    w=np.ones(384,np.float32)
    for i in ids:
        w[32*i:32*(i+1)]=gain
    model.graph.initializer.append(numpy_helper.from_array(w,"ablation_head_gain"))
    model.graph.node.insert(idx+1,helper.make_node("Mul",["ablation_original_head_output","ablation_head_gain"],[terminal]))


def run(o):
    import onnx
    p,docs,_=sample(o.cache,320,150,400,test_offset=o.offset)
    V,T=[{k:v[:o.queries] for k,v in p[s].items()} for s in ("val","test")]
    Y,U=V["labels"],T["labels"]
    xy=[pair_list(B,docs)[0] for B in (V,T)]
    model,tok=assets(o.cache)
    source=onnx.load(str(model))
    clean=[graph_run(source,tok,x,o.threads)[0] for x in xy]
    sv,st=[unpack(z,y) for z,y in zip(clean,(Y,U))]
    cv=cutoff(sv,Y)
    baseline=gate(sv,Y,cv); baseline_rank=query_metrics(sv,Y)["ndcg10"].mean()
    testbase=query_metrics(st,U)
    synth,dom=fixture()
    zs=graph_run(source,tok,synth,o.threads)[0]
    # Controls are fixed from the earlier fit-only selection, never from this held-out window.
    spec=json.loads(o.recipe.read_text())["groups"]["head"]
    H={k:spec[k]["units"] for k in ("contrast","static","norm_band_0")}
    methods={"frozen":([],1.)}
    for group in H:
        for a in ((.65,1.5) if o.compact else (.65,1.25,1.5)):
            methods[f"{group}:{a:g}"]=(H[group],a)
    result={}
    for k,(ids,gain) in methods.items():
        if k=="frozen":
            vv,tt,zz=sv,st,zs
            # Invariant check: a real graph rewrite at unity gain.
            r=onnx.load(str(model));apply_gain(r,H["contrast"],1.)
            if np.max(abs(graph_run(r,tok,synth,o.threads)[0]-zs))>.02:
                raise AssertionError("Gain=1 changed the intact logits")
        else:
            r=onnx.load(str(model));apply_gain(r,ids,gain)
            pair=[graph_run(r,tok,l,o.threads)[0] for l in xy]
            vv,tt=[unpack(x,y) for x,y in zip(pair,(Y,U))]
            zz=graph_run(r,tok,synth,o.threads)[0]
        c=cutoff(vv,Y)
        a=gate(vv,Y,c)
        rank=float(query_metrics(vv,Y)["ndcg10"].mean())
        gaps=zz.reshape(-1,3)
        result[k]={"heads":ids,"gain":gain,"val_gate":a,"val_ndcg10":rank,"threshold":c,
                   "eligible":a["irrelevant_pass"]<=baseline["irrelevant_pass"]+.0025 and rank>=baseline_rank-.0025,
                   "test_gate":gate(tt,U,c),"test_paired":gate_paired(tt,st,U,c,cv),
                   "test_ranking":record(query_metrics(tt,U),testbase),
                   "synthetic_margin":{g:float((gaps[dom==g,0]-gaps[dom==g,1]).mean()) for g in set(dom)}}
        print(k,flush=True)
    eligible=[k for k,v in result.items() if v["eligible"]]
    selected=min(eligible,key=lambda k:(result[k]["val_gate"]["complement_pass"],
                                        result[k]["val_gate"]["irrelevant_pass"],k!="frozen"))
    ans={"offset":o.offset,"queries":{"validation":len(Y),"test":len(U)},"selected":selected,"variants":result}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(ans,separators=(",",":"),sort_keys=True,default=lambda a:a.item())+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/head-gain.json"))
    p.add_argument("--offset",type=int,default=3650)
    p.add_argument("--queries",type=int,default=80)
    p.add_argument("--compact",action="store_true")
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
