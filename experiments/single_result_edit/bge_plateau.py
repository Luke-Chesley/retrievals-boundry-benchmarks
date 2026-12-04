"""Try exact other-query int8 locality on a different retriever and domain."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from quantized_index import scalar_quantize
from quantized_plateau import codes, propose
from run import physical_beta, rank, raw_vectors, unit
from benchmark import dataset, encode


def main(o):
    import onnx
    from tokenizers import Tokenizer
    ids,D,queries,train,test,_=dataset(o.cache,"fiqa")
    cfg=json.loads(Path("models.json").read_text())["bge"]
    f=o.cache/"models"/("bge-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=128);tk.enable_padding(pad_id=0,pad_token="[PAD]")
    doc=scalar_quantize(encode(o.cache,"bge",cfg,D,False,48,o.threads,128,"fiqa"))
    p=sorted(train,key=lambda q:hashlib.sha256(("bge-single-edit:"+q).encode()).digest())[:128]
    order=[*p,*sorted(test)]
    Q=[queries[k] for k in order]
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    code=codes(raw);base=unit(code.astype(np.float32))@doc.T
    indices={p:i for i,p in enumerate(ids)}
    fit={i:{indices[k] for k,v in train[q].items() if v>0 and k in indices} for i,q in enumerate(p)}
    targets=[]
    for i in range(32,len(p)):
        rr=np.argsort(-base[i],kind="stable")
        for j in range(500,520):
            d=int(rr[j])
            if d in fit[i]:
                targets.append((j+1,i,d));break
    ans={"cohort_size":len(raw),"heldout_fiqa_queries":len(test),"documents":len(doc),
         "eligible_near_cutoff_targets":len(targets),"results":[]}
    for before,i,doc_id in sorted(targets)[:o.targets]:
        guard=np.array([q for q in range(len(Q)) if q!=i])
        options=propose(raw,doc,i,doc_id,guard,.8)
        a={"before":before,"conservative_single_bias_options":len(options)}
        if options:
            _,j,x=min(options)
            m=onnx.load(str(ckpt));_,v=physical_beta(m,j,x)
            code2=codes(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))
            score=unit(code2.astype(np.float32))@doc.T
            a.update({"delta":v,"target_rank_after":rank(score[i],doc_id),
                "unchanged_other_query_codes":int(np.all(code2[guard]==code[guard],axis=1).sum()),
                "bitwise_identical_other_query_scores":int(np.all(score[guard]==base[guard],axis=1).sum())})
        ans["results"].append(a)
        print(before,len(options),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(ans,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/bge-plateau.json"))
    p.add_argument("--targets",type=int,default=12)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
