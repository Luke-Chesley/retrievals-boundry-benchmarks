"""Test locality when the target must clear the rank cutoff with a buffer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import K, drift, edits, make_target, physical_beta, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=64);tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    ckpt=f/"model.onnx"
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    base=unit(raw)@d.T
    old=top500(base)
    fit=[i for i,x in enumerate(Q) if not held_out(x)]
    hold=np.array([i for i,x in enumerate(Q) if held_out(x)])
    seq=sorted(fit,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    before,i,item=make_target(unit(raw),d,seq[32:],R,501,520,set())
    out={"original_rank":before,"heldout_queries":len(hold),"tests":{}}
    for limit in (500,490,475,450):
        c=edits(raw[i],d,item,limit=o.max_edit,k=limit)
        if not c:
            out["tests"][str(limit)]={"feasible":False}
            continue
        j,change=min(c,key=lambda x:abs(x[1]))
        model=onnx.load(str(ckpt));_,delta=physical_beta(model,j,change)
        changed=raw_vectors(model.SerializeToString(),tk,cfg,Q,o.threads)
        z=unit(changed)@d.T
        n=top500(z)
        t=n[i,-1]
        r=rank(z[i],item)
        out["tests"][str(limit)]={"feasible":bool(r<=limit),"new_rank":r,
             "abs_single_weight_edit":abs(delta),"post_edit_margin_over_cutoff":float(z[i,item]-z[i,t]),
             "total_target_evictions":int(K-len(np.intersect1d(old[i],n[i]))),
             "other_queries":drift(base,z,old,n,hold)}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/buffered.json"))
    p.add_argument("--max-edit",type=float,default=.8)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
