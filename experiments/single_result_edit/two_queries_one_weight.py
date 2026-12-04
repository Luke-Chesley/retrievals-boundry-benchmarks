"""Look for a single int8 bias change that repairs exactly two query lists."""
import argparse
import json
from pathlib import Path
import numpy as np

from quantized_event_map import score_counts
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import K, physical_beta, raw_vectors, stable_top, top500
from wands_transfer import data, wands_embeddings


def up(v):
    return v["Exact_added"]>v["Exact_removed"] or v["Irrelevant_removed"]>v["Irrelevant_added"]


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads);doc=scalar_quantize(d)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"));tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads);codes0=codes(raw);p=codes0.astype(np.int16)
    b=p.astype(np.float32)@doc.T
    before=top500(b)
    mx=np.max(abs(raw),axis=1);size=mx/127.
    result={"direction_count":0,"directions_with_both_queries_changed_at_cutoff":0,
        "found_improvements_to_both_queries":0,"physical":[]}
    cand=[]
    for j in range(raw.shape[1]):
        v=raw[:,j]
        if np.any(abs(v)>=mx):continue
        for direct in (-1,1):
            e=direct*((p[:,j]+.5*direct)*size-v)
            ijk=np.argsort(e,kind="stable")[:3]
            lower=e[ijk[1]]
            upper=min(e[ijk[2]],np.min(mx-direct*v))
            if not 0<lower<upper or upper-lower<5e-7: continue
            delta=direct*(lower+min(3e-7,(upper-lower)*.25))
            z=raw.copy();z[:,j]+=np.float32(delta)
            simulated=codes(z)
            q=np.flatnonzero(np.any(simulated!=codes0,axis=1))
            if len(q)!=2:continue
            result["direction_count"]+=1
            a=[score_counts(before[i],stable_top(simulated[i].astype(np.float32)@doc.T,K),R[i]) for i in q]
            if all(x["total_added"]>0 for x in a):
                result["directions_with_both_queries_changed_at_cutoff"]+=1
            if all(up(x) for x in a):
                cand.append((j,delta,q,a))
    result["found_improvements_to_both_queries"]=len(cand)
    for j,delta,q,a in cand[:o.physical]:
        m=onnx.load(str(ckpt));_,real_delta=physical_beta(m,j,delta)
        codes1=codes(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))
        new=top500(codes1.astype(np.float32)@doc.T)
        g=np.ones(len(Q),bool);g[q]=False
        result["physical"].append({
            "beta_delta":real_delta,
            "other_queries":int(g.sum()),
            "other_query_codes_unchanged":int(np.all(codes1[g]==codes0[g],axis=1).sum()),
            "other_query_top500_orders_unchanged":int(np.all(new[g]==before[g],axis=1).sum()),
            "target_audits":[score_counts(before[i],new[i],R[i]) for i in q]})
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/two-queries-one-weight.json"))
    p.add_argument("--physical",type=int,default=4)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
