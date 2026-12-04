"""Repair three formulations through one product index feature, not model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from item_edit import assemble, one_coord
from run import K, make_target, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def main(o):
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    q0,d=wands_embeddings(o.cache,Q,D,o.threads)
    fit=[i for i,q in enumerate(Q) if not held_out(q)]
    order=sorted(fit,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    hs=[i for i,q in enumerate(Q) if held_out(q)]
    _,i,item=make_target(q0,d,order[32:],R,501,520,set())
    queries=[Q[i],"I need "+Q[i],"shopping for "+Q[i]]+[Q[k] for k in order[:32]]+[Q[k] for k in hs]
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    ckpt=f/"model.onnx"
    tok=Tokenizer.from_file(str(f/"tokenizer.json"))
    tok.enable_truncation(max_length=64);tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    v=unit(raw_vectors(str(ckpt),tok,cfg,queries,o.threads))
    s=v@d.T
    r=top500(s)
    g=np.arange(3,35)
    h=np.arange(35,len(queries))
    targets=s[np.arange(3),r[:3,-1]]+np.float32(2e-7)
    gaps=targets-s[:3,item]
    direct=np.zeros(len(v),np.float32);direct[:3]=gaps
    item_all=np.full(len(v),max(gaps),np.float32)
    offsets={"exact_three_query_item_overrides":direct,"static_item_bias":item_all}
    options=[]
    for j in range(d.shape[1]):
        changes=[one_coord(v[k],d[item],float(targets[k]),j,limit=o.cap) for k in range(3)]
        if any(x is None for x in changes) or not all(np.sign(changes[0])==np.sign(x) for x in changes):
            continue
        biggest=max(changes,key=abs)
        p=d[item].copy();p[j]+=biggest
        diff=v@unit(p)-v@d[item]
        if (s[:3,item]+diff[:3]>=targets).all():
            before=s[g,item]>=s[g,r[g,-1]]
            after=s[g,item]+diff[g]>=s[g,r[g,-1]]
            moves=int(np.count_nonzero(before!=after))
            options.append((moves,abs(biggest),j,biggest,diff))
    out={"target_required_score_increases":gaps.tolist(),"feasible_single_index_coordinates":len(options),"variants":{}}
    if options:
        _,_,j,delta,diff=min(options,key=lambda x:x[:3])
        offsets["one_normalized_index_feature"]=diff
        out["variants"]["one_normalized_index_feature"]={"coordinate":j,"unnormalized_edit":delta}
    for name,x in offsets.items():
        a=assemble(s,r,item,s[:,item]+x,h,g,0)
        s1=s[:3].copy();s1[:,item]+=x[:3]
        test=top500(s1)
        a["target_ranks"]=[int(np.where(y==item)[0][0])+1 if item in y else None for y in test]
        out["variants"].setdefault(name,{}).update(a)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/robust-item.json"))
    p.add_argument("--cap",type=float,default=.8)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
