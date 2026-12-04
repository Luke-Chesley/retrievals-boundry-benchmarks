"""Separate E5 layer dependence from mismatched encoder/index geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from encoder_layers import bypass, vectors
from benchmark import stable_top
from wands_boundary import metrics
from wands_transfer import data, held_out, wands_embeddings
from semantic_relevance import record


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,rels,_,_=data(o.cache)
    q0,d0=wands_embeddings(o.cache,Q,D,o.threads)
    test=np.flatnonzero([held_out(x) for x in Q])
    words=[Q[i] for i in test]
    config=json.loads(Path("models.json").read_text())["e5"]
    folder=o.cache/"models"/("e5-"+config["revision"][:8])
    tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tok.enable_truncation(max_length=64)
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    ckpt=folder/"model.onnx"
    net=onnx.load(str(ckpt))
    bypass(net,o.layer,o.kind)
    onnx.checker.check_model(net)
    graph=net.SerializeToString()
    token=hashlib.sha256(graph).hexdigest()[:16]
    sorted_ids=np.array(sorted(range(len(D)),key=lambda i:(len(D[i]),i)))
    path=o.cache/"embeddings"/f"wands-ablation-{token}"
    path.mkdir(exist_ok=True,parents=True)
    fragments=[]
    for index,start in enumerate(range(0,len(D),1536)):
        block=path/f"{index:04d}.npy"
        keys=sorted_ids[start:start+1536]
        if not block.exists():
            v=vectors(graph,[D[k] for k in keys],tok,config,o.threads,query=False)
            writing=block.with_suffix(".partial.npy")
            np.save(writing,v,allow_pickle=False);writing.replace(block)
            print(o.kind,"document vectors",start+len(keys),"/",len(D),flush=True)
        fragments.append(np.load(block,allow_pickle=False))
    d1=np.empty_like(d0)
    d1[sorted_ids]=np.concatenate(fragments,axis=0)
    q1=vectors(graph,words,tok,config,o.threads)
    top=lambda q,d:np.stack([stable_top(x,500) for x in q@d.T])
    r0=top(q0[test],d0)
    keys=("exact_recall500","partial_recall500","judgment_coverage","irrelevant_count","unjudged_count")
    evaluate=lambda rank:dict(zip(keys,np.asarray([metrics(rr,rels[i]) for i,rr in zip(test,rank)]).T))
    ref=evaluate(r0)
    result={"layer":o.layer,"kind":o.kind,"queries":len(test),"documents":len(D),"variants":{}}
    for tag,a,b in (("query_only",q1,d0),("document_only",q0[test],d1),("both",q1,d1)):
        r=top(a,b)
        result["variants"][tag]={"candidate_overlap":float(np.mean([np.intersect1d(x,y).size/500 for x,y in zip(r,r0)])),
                                 "metrics":record(evaluate(r),ref)}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/e5-reindex-ffn.json"))
    p.add_argument("--kind",choices=("block","ffn","attention"),default="ffn")
    p.add_argument("--layer",type=int,default=11)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
