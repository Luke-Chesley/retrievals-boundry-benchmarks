"""Compose separate isolated edits without changing unrelated query codes."""
import argparse
import json
from pathlib import Path
import numpy as np

from quantized_event_map import events, score_counts
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import drift, physical_beta, raw_vectors, stable_top, top500, unit
from wands_transfer import data, wands_embeddings
from semantic_relevance import normalized_query, sample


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
    before=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    original=codes(before)
    s=original.astype(np.float32)@docs.T
    initial=top500(s)
    people=set();cols=set();accepted=[]
    for i,j,sign,delta in events(before):
        if i in people or j in cols:
            continue
        a=stable_top(s[i]+sign*docs[:,j],500)
        q=score_counts(initial[i],a,R[i])
        if not (q["Exact_added"]>q["Exact_removed"] or q["Irrelevant_removed"]>q["Irrelevant_added"]):
            continue
        net=onnx.load(str(ckpt));_,act=physical_beta(net,j,delta)
        p=codes(raw_vectors(net.SerializeToString(),tk,cfg,Q,o.threads))
        if not np.array_equal(np.flatnonzero(np.any(p!=original,axis=1)),[i]):
            continue
        exact=stable_top(p[i].astype(np.float32)@docs.T,500)
        qa=score_counts(initial[i],exact,R[i])
        if not (qa["Exact_added"]>qa["Exact_removed"] or qa["Irrelevant_removed"]>qa["Irrelevant_added"]):
            continue
        accepted.append((i,j,act,p[i].copy(),qa))
        people.add(i);cols.add(j)
        if len(accepted)>=o.edits:break
    m=onnx.load(str(ckpt))
    for i,j,dv,row,change in accepted:
        physical_beta(m,j,dv)
    x=codes(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))
    z=np.array([i for i in range(len(Q)) if i not in people])
    new=top500(x.astype(np.float32)@docs.T)
    out={"distinct_edited_weights":len(accepted),"target_queries":len(people),"remaining_queries":len(z),
          "untouched_other_query_codes":int(np.sum(np.all(x[z]==original[z],axis=1))),
          "untouched_other_query_rankings":int(np.sum(np.all(new[z]==initial[z],axis=1))),"targets":[]}
    for i,j,act,p,v in accepted:
        out["targets"].append({"combined_matches_single_edit_code":bool(np.array_equal(x[i],p)),
                  "single_edit_known_judgment_changes":v,"combined_known_judgment_changes":score_counts(initial[i],new[i],R[i])})
    if o.external:
        E,_,_=sample(o.cache,32,32,o.external+30,test_offset=1650)
        known={normalized_query(x) for x in Q}
        qs=[x for x in E["test"]["titles"] if normalized_query(x) not in known][:o.external]
        r1=codes(raw_vectors(str(ckpt),tk,cfg,qs,o.threads))
        r2=codes(raw_vectors(m.SerializeToString(),tk,cfg,qs,o.threads))
        a=unit(r1.astype(np.float32))@docs.T
        b=unit(r2.astype(np.float32))@docs.T
        out["external_churn_only"]=drift(a,b,top500(a),top500(b),np.arange(len(qs)))
    out["stored_edits"]=[(j,float(dv)) for _,j,dv,_,_ in accepted]
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/plateau-composition.json"))
    p.add_argument("--external",type=int,default=0)
    p.add_argument("--edits",type=int,default=5)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
