"""Bypass physical E5 query layers against the intact full WANDS document index."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dense_geometry import unit
from benchmark import stable_top
from wands_boundary import metrics
from wands_transfer import data, held_out, wands_embeddings
from semantic_relevance import record


def bypass(model,l,kind):
    from onnx import helper
    nodes={n.name:n for n in model.graph.node}
    p=f"/encoder/layer.{l}"
    att=nodes[p+"/attention/output/Add"]
    ffn=nodes[p+"/output/Add"]
    final=nodes[p+"/output/LayerNorm/Add_1"]
    node,source={"block":(final,att.input[1]),"attention":(att,att.input[1]),
                 "ffn":(ffn,ffn.input[1])}[kind]
    node.CopyFrom(helper.make_node("Identity",[source],[node.output[0]],name=node.name))


def vectors(graph,labels,tok,config,threads,query=True):
    import onnxruntime as ort
    s=ort.SessionOptions();s.intra_op_num_threads=threads;s.inter_op_num_threads=1
    s.log_severity_level=3
    session=ort.InferenceSession(graph,sess_options=s,providers=["CPUExecutionProvider"])
    prefix=config["query_prefix" if query else "doc_prefix"]
    output=[]
    for start in range(0,len(labels),64):
        batch=tok.encode_batch([prefix+x for x in labels[start:start+64]])
        ids=np.array([x.ids for x in batch],np.int64)
        mask=np.array([x.attention_mask for x in batch],np.int64)
        numpy={"input_ids":ids,"attention_mask":mask,"token_type_ids":np.zeros_like(ids)}
        h=session.run(None,{x.name:numpy[x.name] for x in session.get_inputs()})[0]
        output.append(unit(((h*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)).astype(np.float32)))
    return np.concatenate(output)


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,rels,_,_=data(o.cache)
    x,docs=wands_embeddings(o.cache,Q,D,o.threads)
    test=np.flatnonzero([held_out(t) for t in Q])
    q=[Q[i] for i in test]
    ys=[rels[i] for i in test]
    cfg=json.loads(Path("models.json").read_text())["e5"]
    folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
    ckpt=folder/"model.onnx"
    tokenizer=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"),pad_token="[PAD]")
    tf=lambda all_:np.array([metrics(row,r) for row,r in zip(all_,ys)])
    fields=("exact_recall500","partial_recall500","judgment_coverage","irrelevant_count","unjudged_count")
    top=lambda v:np.stack([stable_top(s,500) for s in v@docs.T])
    as_dict=lambda m:dict(zip(fields,m.T))
    base=top(x[test])
    original=as_dict(tf(base))
    ref=vectors(str(ckpt),q,tokenizer,cfg,o.threads)
    error=float(np.max(np.abs(ref-x[test])))
    if error>.003:
        raise ValueError(f"Unexpected intact encoder mismatch: {error}")
    result={"model":cfg["id"],"queries":len(test),"documents":len(D),
            "query_forward_max_abs_replay_error":error,"variants":{}}
    for layers,kind in (((0,),"block"),((5,),"block"),((11,),"block"),((11,),"attention"),
                        ((11,),"ffn"),((10,11),"block")):
        m=onnx.load(str(ckpt))
        for l in layers:
            bypass(m,l,kind)
        onnx.checker.check_model(m)
        qv=vectors(m.SerializeToString(),q,tokenizer,cfg,o.threads)
        rank=top(qv)
        overlap=float(np.mean([np.intersect1d(a,b).size/500 for a,b in zip(rank,base)]))
        result["variants"][f"{kind}:{','.join(map(str,layers))}"]={
            "query_cosine_to_intact":float(np.sum(qv*x[test],axis=1).mean()),
            "mean_top500_overlap":overlap,
            "metrics":record(as_dict(tf(rank)),original)}
        print(kind,layers,flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/e5-query-layers.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
