"""Can one beta edit exploit int8 plateaus so other query scores stay identical?"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from quantized_index import scalar_quantize
from run import K, physical_beta, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def codes(raw):
    scale=np.maximum(np.abs(raw).max(axis=1,keepdims=True),1e-9)/127.
    return np.clip(np.rint(raw/scale),-127,127).astype(np.int16)


def upper(raw,j,sign):
    # Conservative: skip j if it already sets the dynamic range in any guard
    # row. Otherwise both guards keep the old per-row scale until j moves past it.
    vmax=np.max(abs(raw),axis=1)
    value=raw[:,j]
    if np.any(abs(value)>=vmax):
        return 0.
    s=vmax/127.
    i=np.rint(value/s)
    t=sign*((i+.5*sign)*s-value)
    tscale=vmax-sign*value
    dist=float(np.min(np.minimum(t,tscale)))
    return max(0.,dist*(1.-2e-4))


def propose(raw,d,i,item,guard,cap):
    v=raw[i]
    scale=np.max(abs(v))/127.
    z=codes(v[None,:])[0]
    s=d@z.astype(np.float32)
    out=[]
    for j in range(raw.shape[1]):
        if abs(v[j])>=127*scale:
            continue
        for sign in (-1,1):
            lim=min(cap,upper(raw[guard],j,sign),127*scale-sign*v[j])
            if lim<1e-9:continue
            end=int(round((v[j]+sign*lim)/scale))
            for new in range(int(z[j])+sign,end+sign,sign):
                q=s+(new-z[j])*d[:,j]
                if rank(q,item)>K:continue
                mag=sign*((new-.5*sign)*scale-v[j])+2e-7
                if 0<mag<lim:
                    out.append((mag,j,sign*mag))
                break
    return out


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    docs=scalar_quantize(d)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"));tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    coded=codes(raw)
    base=unit(coded.astype(np.float32))@docs.T
    orig=top500(base)
    pick=[i for i,q in enumerate(Q) if not held_out(q)]
    order=sorted(pick,key=lambda i:hashlib.sha256(("quant-plateau:"+normalized_query(Q[i])).encode()).digest())
    audit=np.asarray([i for i,q in enumerate(Q) if held_out(q)])
    target=[]
    for i in order[32:]:
        rr=np.argsort(-base[i],kind="stable")
        for r in range(500,520):
            p=int(rr[r])
            if R[i].get(p)==3:
                target.append((r+1,i,p));break
    decisions=[]
    for before,i,item in sorted(target)[:o.targets]:
        ans={"before":before,"methods":{}}
        for label,guards in (("whole_cohort",np.array([j for j in range(len(Q)) if j!=i])),
                              ("fit_guard_32",np.asarray(order[:32]))):
            options=propose(raw,docs,i,item,guards,.8)
            if not options:
                ans["methods"][label]={"feasible_under_conservative_screen":0};continue
            _,j,delta=min(options)
            m=onnx.load(str(ckpt));_,dv=physical_beta(m,j,delta)
            replay=raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads)
            c=codes(replay)
            score=unit(c.astype(np.float32))@docs.T
            ranked=top500(score)
            ans["methods"][label]={"candidate_edits":len(options),
                 "beta_coordinate":j,"beta_delta":dv,"target_new_rank":rank(score[i],item),
                 "guard_code_vectors_unchanged":int(np.all(c[guards]==coded[guards],axis=1).sum()),
                 "guard_score_rows_bitwise_unchanged":int(np.all(score[guards]==base[guards],axis=1).sum()),
                 "guard_rank_lists_identical":int(np.all(ranked[guards]==orig[guards],axis=1).sum()),
                 "same_query_other_items_scores_changed":int(np.count_nonzero(
                        score[i,np.arange(len(D))!=item]!=base[i,np.arange(len(D))!=item])),
                 "designated_guards":len(guards),
                 "unseen_code_vectors_unchanged":int(np.all(c[audit]==coded[audit],axis=1).sum()),
                 "unseen_score_rows_bitwise_unchanged":int(np.all(score[audit]==base[audit],axis=1).sum()),
                 "unseen_membership_changes":sum(set(a)!=set(b) for a,b in zip(ranked[audit],orig[audit]))}
        decisions.append(ans)
    out={"scope":"fixed WANDS int8 query and document vectors; exact dot scorer on dequantized, normalized vectors",
         "eligible_targets":len(target),"trials":decisions,
         "caveat":"Conservative search skips a coordinate if it sets any protected query scale. A miss is not an exhaustive impossibility proof."}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/quantized-plateau.json"))
    p.add_argument("--targets",type=int,default=12)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
