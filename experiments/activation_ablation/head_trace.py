"""Read CLS-to-token attention for every head and layer beside causal tests."""
import argparse
import json
from pathlib import Path
import numpy as np

from run import graph_run
from token_patch import positions_and_pairs
from verifier_cache import assets


def add_attention_traces(m,ls):
    from onnx import helper,TensorProto,numpy_helper
    m.graph.input.append(helper.make_tensor_value_info("ablation_token_indices",TensorProto.INT64,[None,2]))
    m.graph.initializer.append(numpy_helper.from_array(np.array(0,np.int64),"edge_trace_cls"))
    for l in ls:
        a=f"/bert/encoder/layer.{l}/attention/self/Softmax_output_0"
        s=f"edge_trace_row_{l}";t=f"edge_trace_transpose_{l}";u=f"ablation_trace_{l}"
        m.graph.node.extend(
            [helper.make_node("Gather",[a,"edge_trace_cls"],[s],axis=2),
             helper.make_node("Transpose",[s],[t],perm=[0,2,1]),
             helper.make_node("GatherND",[t,"ablation_token_indices"],[u])])
        m.graph.output.append(helper.make_tensor_value_info(u,TensorProto.FLOAT,[None,12]))


def run(o):
    import onnx
    model,tok=assets(o.cache)
    a=onnx.load(str(model))
    ls=tuple(range(6))
    add_attention_traces(a,ls)
    out={}
    for side in ("query","item"):
        pairs,tokpos,near,domains=positions_and_pairs(tok,side)
        x,h=graph_run(a,tok,pairs,o.threads,ls,token_positions=tokpos)
        x2,c=graph_run(a,tok,pairs,o.threads,ls,token_positions=near)
        if not np.array_equal(x,x2):
            raise ValueError("Observational instrumentation affected logits")
        data={}
        for l in ls:
            A,B=h[l],c[l]
            data[str(l)]={}
            for domain in ("shopping","support"):
                pick=np.repeat(domains==domain,2)
                ic=A[pick][0::2];iw=A[pick][1::2]
                loc=B[pick].mean(0)
                delta=(ic-iw).mean(0)
                data[str(l)][domain]=[{"head":i,"correct":float(ic[:,i].mean()),
                     "wrong":float(iw[:,i].mean()),"near_token_control":float(loc[i]),
                     "correct_minus_wrong_avg":float(delta[i])} for i in range(12)]
        out[side]=data
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/head-trace.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
