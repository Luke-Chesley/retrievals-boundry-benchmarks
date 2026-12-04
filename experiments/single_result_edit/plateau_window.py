"""Measure sensitivity of the one-weight int8 locality success."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from quantized_plateau import codes, upper
from quantized_index import scalar_quantize
from run import physical_beta, rank, raw_vectors, stable_top, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer
    P=Path("experiments/single_result_edit/quantized-plateau.json")
    recipe=json.loads(P.read_text())["trials"]
    ind=next(k for k,r in enumerate(recipe) if r["methods"]["whole_cohort"].get("candidate_edits",0)>0)
    r0=recipe[ind]["methods"]["whole_cohort"];j=r0["beta_coordinate"];delta=r0["beta_delta"]
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads);docs=scalar_quantize(d)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    home=o.cache/"models"/("e5-"+cfg["revision"][:8]);path=home/"model.onnx"
    tk=Tokenizer.from_file(str(home/"tokenizer.json"))
    tk.enable_truncation(max_length=64);tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(path),tk,cfg,Q,o.threads)
    z=codes(raw);original=unit(z.astype(np.float32))@docs.T
    fit=[i for i,q in enumerate(Q) if not held_out(q)]
    order=sorted(fit,key=lambda i:hashlib.sha256(("quant-plateau:"+normalized_query(Q[i])).encode()).digest())
    selected=[]
    for i in order[32:]:
        rr=np.argsort(-original[i],kind="stable")
        for r in range(500,520):
            p=int(rr[r])
            if R[i].get(p)==3:
                selected.append((r+1,i,p));break
    before,i,item=sorted(selected)[ind]
    g=np.array([k for k in range(len(Q)) if k!=i])
    old_top=set(stable_top(original[i],500))
    sign=float(np.sign(delta))
    out={"selected_original_rank":before,"recorded_delta":delta,
         "conservative_next_guard_code_threshold":upper(raw[g],j,sign),
         "trials":{}}
    for mult in (.8,.95,.99,1.,1.01,1.05,1.25,2.):
        scalar=np.float32(delta*mult)
        x=raw.copy();x[:,j]+=scalar
        typ="analytic"
        if mult in (.95,1.,1.05):
            m=onnx.load(str(path));_,step=physical_beta(m,j,float(scalar))
            x=raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads)
            typ="physical"
        changed=codes(x)
        q8=unit(changed.astype(np.float32))
        score=q8@docs.T
        new_top=set(stable_top(score[i],500))
        out["trials"][str(mult)]={"target_added_judgments":[R[i].get(int(k),"unjudged") for k in sorted(new_top-old_top)],
               "target_evicted_judgments":[R[i].get(int(k),"unjudged") for k in sorted(old_top-new_top)],
               "method":typ,"quantized_target_rank":rank(score[i],item),
               "other_codes_unchanged":int(np.sum(np.all(changed[g]==z[g],axis=1))),
               "other_score_rows_bitwise_unchanged":int(np.sum(np.all(score[g]==original[g],axis=1))),
               "target_query_other_scores_changed":int(np.sum(
                 score[i,np.arange(len(D))!=item]!=original[i,np.arange(len(D))!=item])),
               "float_target_rank":rank(unit(x[i])@d.T,item)}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/plateau-window.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
