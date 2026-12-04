"""Trace and replace only the contextual token that differentiates a variant."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from run import graph_run
from verifier_cache import assets, TOKENS
from verifier_challenge import fixture


def positions_and_pairs(path, side):
    tk=Tokenizer.from_file(str(path))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    triples,layout=fixture()
    wrong_queries={(d,triples[3*i+1][1]):triples[3*i+1][0] for i,d in enumerate(layout)}
    target_segment=1 if side=="item" else 0
    chosen=[]; tokens=[]; other=[]; domain=[]
    for i,kind in enumerate(layout):
        a,b=triples[3*i:3*i+2]
        if side=="query":
            b=(wrong_queries[(kind,a[1])],a[1])
        ea,eb=tk.encode_batch([a,b])
        if len(ea.ids)!=len(eb.ids):
            continue
        change=np.flatnonzero(np.asarray(ea.ids)!=np.asarray(eb.ids))
        same=next((j for j in range(len(ea.ids)-2,0,-1)
             if ea.type_ids[j]==eb.type_ids[j]==target_segment and ea.ids[j]==eb.ids[j]
             and not ea.special_tokens_mask[j]),None)
        if len(change)!=1 or same is None or ea.type_ids[change[0]]!=target_segment:
            continue
        chosen.extend([a,b]); tokens.extend([change[0]]*2); other.extend([same]*2); domain.append(kind)
    return chosen,np.asarray(tokens),np.asarray(other),np.asarray(domain)


def add_index(m):
    from onnx import helper,TensorProto
    m.graph.input.append(helper.make_tensor_value_info("ablation_token_indices",TensorProto.INT64,[None,2]))


def edit(m,layers,trace):
    from onnx import helper,TensorProto
    add_index(m)
    for layer in layers:
        tensor=f"/bert/encoder/layer.{layer}/output/LayerNorm/Add_1_output_0"
        if trace:
            name=f"ablation_trace_{layer}"
            m.graph.node.append(helper.make_node("GatherND",[tensor,"ablation_token_indices"],[name]))
            m.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,[None,384]))
        else:
            assert len(layers)==1
            m.graph.input.append(helper.make_tensor_value_info("ablation_token_donor",TensorProto.FLOAT,[None,384]))
            at=next(i for i,n in enumerate(m.graph.node) if tensor in n.output)
            n=m.graph.node[at]
            n.output[list(n.output).index(tensor)]="ablation_stream_before_token"
            m.graph.node.insert(at+1,helper.make_node("ScatterND",
               ["ablation_stream_before_token","ablation_token_indices","ablation_token_donor"],[tensor]))


def stats(z,y,domains):
    a=z.reshape(-1,2); b=y.reshape(-1,2)
    k={}
    for d in ("shopping","support"):
        use=domains==d
        diff=a[use,0]-a[use,1]
        shifts=a[use]-b[use]
        k[d]={"queries":int(np.sum(use)),"correct_minus_wrong":float(np.mean(diff)),
              "right_above_wrong":float(np.mean(diff>0)),"right_score_shift":float(np.mean(shifts[:,0])),
              "wrong_score_shift":float(np.mean(shifts[:,1]))}
    return k


def go(o):
    import onnx
    model,path=assets(o.cache)
    pairs,pos,control,domains=positions_and_pairs(path,o.side)
    if not len(pairs):
        raise ValueError("Tokenizer did not supply aligned single-token cases")
    layers=tuple(range(6))
    orig=onnx.load(str(model)); edit(orig,layers,True)
    base,h=graph_run(orig,path,pairs,o.threads,layers,token_positions=pos)
    baseline2,hc=graph_run(orig,path,pairs,o.threads,layers,token_positions=control)
    if not np.array_equal(base,baseline2):
        raise AssertionError("Measurement itself altered scores")
    z={"side":o.side,"base":stats(base,base,domains),"layers":{}}
    swap=np.arange(len(pairs))^1
    for l in layers:
        m=onnx.load(str(model));edit(m,(l,),False)
        # Cross-patch exact and wrong items' single variant token. As a control, swap equally
        # many contextual vectors for an unchanged item token instead.
        norm=graph_run(m,path,pairs,o.threads,token_positions=pos,token_donor=h[l])[0]
        e=float(np.max(abs(norm-base)))
        if e>.02:
            raise ValueError(f"Self patch not invariant on layer {l}: {e}")
        patched=graph_run(m,path,pairs,o.threads,token_positions=pos,token_donor=h[l][swap])[0]
        ctrl=graph_run(m,path,pairs,o.threads,token_positions=control,token_donor=hc[l][swap])[0]
        z["layers"][str(l)]={"self_patch_max_abs":e,"variant_token_swap":stats(patched,base,domains),
                              "unchanged_token_swap":stats(ctrl,base,domains)}
        print("patch one token layer",l,flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(z,indent=2)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--side",choices=("item","query"),default="item")
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/token-patch.json"))
    go(p.parse_args())
