"""Test whether int8 locality survives widening the pool of protected queries."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from quantized_plateau import codes, propose
from quantized_index import scalar_quantize
from run import physical_beta, rank, raw_vectors, unit
from semantic_relevance import sample
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    docs=scalar_quantize(d)
    W={normalized_query(q) for q in Q}
    E,_,_=sample(o.cache,32,32,o.external+50,test_offset=1650)
    ex=[t for t in E["test"]["titles"] if normalized_query(t) not in W][:o.external]
    both=[*Q,*ex]
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"));tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    original=raw_vectors(str(ckpt),tk,cfg,both,o.threads)
    c0=codes(original)
    base=unit(c0[:len(Q)].astype(np.float32))@docs.T
    pick=[i for i,q in enumerate(Q) if not held_out(q)]
    order=sorted(pick,key=lambda i:hashlib.sha256(("quant-plateau:"+normalized_query(Q[i])).encode()).digest())
    targets=[]
    for i in order[32:]:
        rr=np.argsort(-base[i],kind="stable")
        for r in range(500,520):
            j=int(rr[r])
            if R[i].get(j)==3:
                targets.append((r+1,i,j))
                break
    levels=sorted(set((0,128,256,500,len(ex))))
    levels=[q for q in levels if q<=len(ex)]
    results=[]
    for r,i,item in sorted(targets)[:o.targets]:
        counts={}
        last=None
        for level in levels:
            guard=np.array([z for z in range(len(Q)+level) if z!=i])
            options=propose(original,docs,i,item,guard,.8)
            counts[str(level)]=len(options)
            if options:
                last=(level,guard,min(options))
        out={"pre_edit_rank":r,"feasible_options_by_added_guard_queries":counts}
        if last:
            level,guard,(_,j,delta)=last
            m=onnx.load(str(ckpt));_,dlt=physical_beta(m,j,delta)
            d0=raw_vectors(m.SerializeToString(),tk,cfg,both,o.threads)
            c=codes(d0)
            remaining=np.arange(len(Q)+level,len(both))
            check=unit(c[i].astype(np.float32))@docs.T
            out["largest_guard_physical_replay"]={"additional_guards":level,"target_rank":rank(check,item),
                 "unchanged_guard_codes":int(np.all(c[guard]==c0[guard],axis=1).sum()),
                 "guard_count":len(guard),"parameter_delta":dlt,
                 "additional_unconstrained_queries":len(remaining),
                 "unchanged_unconstrained_codes":int(np.all(c[remaining]==c0[remaining],axis=1).sum())}
        results.append(out)
        print(r,counts,flush=True)
    ret={"number_of_external_queries":len(ex),"levels":levels,"targets":results,
         "scope":"The extra guard strings are treated as constraints, not independent test queries; the index remains WANDS."}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(ret,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/plateau-scale.json"))
    p.add_argument("--external",type=int,default=1000)
    p.add_argument("--targets",type=int,default=6)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
