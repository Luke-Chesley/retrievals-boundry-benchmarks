"""Reversible, query-number-specific attention bias with a natural held-out gate test."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer

from run import graph_run, pair_list
from token_patch import positions_and_pairs, stats
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets, TOKENS


def bias_graph(m,layer=5):
    from onnx import helper,TensorProto
    name=f"/bert/encoder/layer.{layer}/attention/self/Softmax"
    i=next(i for i,n in enumerate(m.graph.node) if n.name==name)
    old=m.graph.node[i].input[0]
    m.graph.node[i].input[0]="edge_logits_after_bias"
    m.graph.input.extend([
        helper.make_tensor_value_info("ablation_edge_indices",TensorProto.INT64,[None,4]),
        helper.make_tensor_value_info("ablation_edge_logits",TensorProto.FLOAT,[None]),
    ])
    # Read the actual selected logits before adding the requested bias.
    middle=[helper.make_node("GatherND",[old,"ablation_edge_indices"],["edge_original_subset"]),
            helper.make_node("Add",["edge_original_subset","ablation_edge_logits"],["edge_biased_subset"]),
            helper.make_node("ScatterND",[old,"ablation_edge_indices","edge_biased_subset"],["edge_logits_after_bias"])]
    for j,n in enumerate(middle):
        m.graph.node.insert(i+j,n)


def number_pos(tk,pairs):
    ids=[]
    for q,d in pairs:
        x=tk.encode(q,d)
        matches=[j for j,(a,b) in enumerate(x.offsets) if x.type_ids[j]==0
                 and not x.special_tokens_mask[j] and re.fullmatch(r"[0-9]+",q[a:b])]
        ids.append(matches[0] if len(matches)==1 else -1)
    return np.array(ids)


def run(o):
    import onnx
    ckpt,tkpath=assets(o.cache)
    tk=Tokenizer.from_file(str(tkpath));tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    P,docs,_=sample(o.cache,320,150,o.test_n,test_offset=o.offset)
    cohorts=[]
    for part in ("val","test"):
        B=P[part]
        # Restricted to query text, not labels or scores. No selection among results.
        can=np.array([len(re.findall(r"\b[0-9]+\b",q))==1 for q in B["titles"]])
        Bs={k:(np.asarray(v)[can] if hasattr(v,"shape") else [s for s,j in zip(v,can) if j])
            for k,v in B.items()}
        pairs,_=pair_list(Bs,docs)
        pos=number_pos(tk,pairs)
        cohorts.append((Bs["labels"],pairs,pos))
    Y,U=[a[0] for a in cohorts]
    base_graph=onnx.load(str(ckpt));edited=onnx.load(str(ckpt));bias_graph(edited)
    heads=json.loads(o.recipe.read_text())["groups"]["head"]
    selected=heads["contrast"]["units"]
    control=heads["norm_band_0"]["units"]
    sp,spos,_,sd=positions_and_pairs(tkpath,"query")
    bz=graph_run(base_graph,tkpath,sp,o.threads)[0]
    if np.max(abs(bz-graph_run(edited,tkpath,sp,o.threads,edge_positions=spos,edge_heads=selected,
                              edge_bias=0.)[0]))>.02:
        raise ValueError("Zero bias changed baseline on authored pairs")
    cand={"frozen":([],0.),"selected:-1":(selected,-1.),"selected:+1":(selected,1.),
          "selected:+2":(selected,2.),"control:+1":(control,1.),"all:+1":(list(range(12)),1.)}
    report={}
    for name,(h,boost) in cand.items():
        values=[graph_run(edited,tkpath,pairs,o.threads,edge_positions=pos,edge_heads=h,edge_bias=boost)[0]
                for _,pairs,pos in cohorts]
        a,b=[unpack(x,y) for x,y in zip(values,(Y,U))]
        c=cutoff(a,Y)
        g=gate(a,Y,c)
        r=query_metrics(a,Y)["ndcg10"].mean()
        if name=="frozen":
            old=b;thr=c;bg=g;br=r
        synthetic=graph_run(edited,tkpath,sp,o.threads,edge_positions=spos,edge_heads=h,edge_bias=boost)[0]
        report[name]={"heads":h,"bias":boost,"threshold":c,"val":g,"val_ndcg10":float(r),
                      "test":gate(b,U,c),"paired_test":gate_paired(b,old,U,c,thr),
                      "ranking":record(query_metrics(b,U),query_metrics(old,U)),
                      "eligible":g["irrelevant_pass"]<=bg["irrelevant_pass"]+.0025 and r>=br-.0025,
                      "synthetic":stats(synthetic,bz,sd)}
        print(name,flush=True)
    allowed=[k for k,z in report.items() if z["eligible"]]
    winner=min(allowed,key=lambda k:(report[k]["val"]["complement_pass"],
                  report[k]["val"]["irrelevant_pass"],k!="frozen"))
    result={"test_offset":o.offset,"available_test_queries":len(P["test"]["titles"]),
            "numeric_val_queries":len(Y),"numeric_test_queries":len(U),"selected":winner,
            "touched_pairs":{k:int((x[2]>=0).sum()) for k,x in zip(("val","test"),cohorts)},
            "pair_counts":{k:{str(y):int((z[0]==y).sum()) for y in range(4)} for k,z in zip(("val","test"),cohorts)},
            "variants":report}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(result,separators=(",",":"),sort_keys=True,default=lambda a:a.item())+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/edge-gain.json"))
    p.add_argument("--offset",type=int,default=4050)
    p.add_argument("--test-n",type=int,default=1000)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
