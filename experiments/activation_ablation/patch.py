"""Swap only the CLS vector across counterfactual pairs; measure score transfer."""
import argparse
import json
from pathlib import Path
import numpy as np
from run import graph_run, add_traces
from verifier_cache import assets
from verifier_challenge import fixture


def patch_cls(m,layer):
    import onnx
    from onnx import helper,TensorProto,numpy_helper
    out=f"/bert/encoder/layer.{layer}/output/LayerNorm/Add_1_output_0"
    splice=next(i for i,n in enumerate(m.graph.node) if out in n.output)
    node=m.graph.node[splice]
    node.output[list(node.output).index(out)]="ablation_prepatch"
    for k,v in {"start":1,"end":np.iinfo(np.int64).max,"axis":1}.items():
        m.graph.initializer.append(numpy_helper.from_array(np.array([v],np.int64),"ablation_"+k))
    m.graph.input.append(helper.make_tensor_value_info("ablation_patch",TensorProto.FLOAT,[None,1,384]))
    more=[helper.make_node("Slice",["ablation_prepatch","ablation_start","ablation_end","ablation_axis"],["ablation_tail"]),
          helper.make_node("Concat",["ablation_patch","ablation_tail"],[out],axis=1)]
    for i,n in enumerate(more):
        m.graph.node.insert(splice+1+i,n)
    onnx.checker.check_model(m)


def stats(z,base,dom):
    z=z.reshape(-1,3);base=base.reshape(-1,3)
    return {d:{"queries":int((dom==d).sum()),
               "swap_right_into_wrong_logit_delta":float((z[dom==d,1]-base[dom==d,1]).mean()),
               "swap_wrong_into_right_logit_delta":float((z[dom==d,0]-base[dom==d,0]).mean()),
               "right_minus_wrong_mean":float((z[dom==d,0]-z[dom==d,1]).mean()),
               "right_above_wrong":float((z[dom==d,0]>z[dom==d,1]).mean())} for d in ("shopping","support")}


def main(o):
    import onnx
    ckpt,tk=assets(o.cache)
    pairs,domains=fixture()
    L=(0,2,5)
    m=onnx.load(str(ckpt));add_traces(m,L)
    z,h=graph_run(m,tk,pairs,o.threads,L)
    out={"intact":stats(z,z,domains),"layers":{}}
    right=np.arange(0,len(pairs),3);wrong=right+1
    ordered=np.arange(len(pairs))
    swap=ordered.copy();swap[right]=wrong;swap[wrong]=right
    unrelated=ordered.copy()
    # Half-turn rotation within each domain, keeping donor label and template family apart.
    for d in set(domains):
        ix=np.flatnonzero(domains==d)
        shuffled=np.roll(ix,len(ix)//2)
        unrelated[3*ix]=3*shuffled+1
        unrelated[3*ix+1]=3*shuffled
    for l in L:
        G=onnx.load(str(ckpt));patch_cls(G,l)
        intact=graph_run(G,tk,pairs,o.threads,patch=h[l])[0]
        err=float(np.max(np.abs(intact-z)))
        if err > .02:
            raise AssertionError(f"Self patch mismatch layer {l}: {err}")
        swapped=graph_run(G,tk,pairs,o.threads,patch=h[l][swap])[0]
        other=graph_run(G,tk,pairs,o.threads,patch=h[l][unrelated])[0]
        out["layers"][str(l)]={"self_patch_max_error":err,"same_query":stats(swapped,z,domains),
                              "unrelated_donor":stats(other,z,domains)}
        print("patch layer",l,flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,indent=2)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/patch.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
