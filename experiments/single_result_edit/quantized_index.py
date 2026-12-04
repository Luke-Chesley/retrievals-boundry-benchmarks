"""Check whether a physical cutoff repair survives coarse cosine replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import K, drift, edits, make_target, physical_beta, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def scalar_quantize(v):
    scale=np.maximum(np.abs(v).max(axis=1,keepdims=True),1e-9)/127.
    return unit((np.clip(np.rint(v/scale),-127,127).astype(np.int8)*scale).astype(np.float32))


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=64);tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    q=unit(raw)
    fit=[i for i,x in enumerate(Q) if not held_out(x)]
    held=np.array([i for i,x in enumerate(Q) if held_out(x)])
    key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest()
    before,i,item=make_target(q,d,sorted(fit,key=key)[32:],R,o.lo,o.hi,set())
    d8=scalar_quantize(d)
    pool={"exact_float":(q,d),"int8_items":(q,d8),"int8_both":(scalar_quantize(q),d8)}
    out={"query_count":len(Q),"documents":len(D),"before_float":before,
         "variants":{},"quantization":"rowwise symmetric int8 quantize/dequantize, renormalize to unit length, then exhaustively score; not an ANN benchmark."}
    baselines={k:(a@b.T,b) for k,(a,b) in pool.items()}
    for cap in o.cuts:
        vals=edits(raw[i],d,item,k=cap,limit=.8)
        if not vals:
            continue
        j,delta=min(vals,key=lambda r:abs(r[1]))
        m=onnx.load(str(ckpt));_,actual=physical_beta(m,j,delta)
        x=unit(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))
        x8=scalar_quantize(x)
        per={}
        for kind,(v,centers) in baselines.items():
            after=(x8 if kind=="int8_both" else x)@centers.T
            old,new=top500(v),top500(after)
            per[kind]={"baseline_rank":rank(v[i],item),"new_rank":rank(after[i],item),
             "repaired":bool(rank(after[i],item)<=K),"other_queries":drift(v,after,old,new,held)}
        out["variants"][str(cap)]={"beta_index":j,"beta_delta":actual,"index_modes":per}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/quantized-index.json"))
    p.add_argument("--lo",type=int,default=501)
    p.add_argument("--hi",type=int,default=520)
    p.add_argument("--cuts",nargs="+",type=int,default=(500,490,475,450))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
