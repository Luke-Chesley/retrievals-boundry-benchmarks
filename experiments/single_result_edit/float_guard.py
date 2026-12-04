"""Repair finite-cohort rank violations caused by a near-tie at physical replay."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from protected import actual_changed, solve
from run import K, drift, make_target, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tok=Tokenizer.from_file(str(f/"tokenizer.json"));tok.enable_truncation(max_length=64)
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    v=raw_vectors(str(ckpt),tok,cfg,Q,o.threads)
    frozen=unit(v)@d.T;old=top500(frozen)
    ids=[i for i,t in enumerate(Q) if not held_out(t)]
    order=sorted(ids,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    saved=json.loads(o.seed.read_text())
    r,i,item=make_target(unit(v),d,order[32:],R,501,520,set())
    x=np.zeros(d.shape[1],np.float64)
    for j,a in saved["supports"]["384"]["indices_and_deltas"]:
        x[j]=a
    if r!=saved["target_rank_before"]:
        raise AssertionError("Stored repair has a different target cohort")
    protected=np.array([k for k in range(len(Q)) if k!=i])
    opts=np.arange(d.shape[1])
    norms=np.linalg.norm(v,axis=1).astype(np.float64)
    double=frozen.astype(np.float64)*norms[:,None]
    local=double[protected]
    old_sets=old[protected]
    stored=[]
    extra={}
    result={"target_before":r,"closed_cohort":True,"guard_queries":len(protected),"passes":stored}
    for step in range(o.passes):
        model=onnx.load(str(ckpt));mut=actual_changed(model,opts,x)
        actual=unit(raw_vectors(model.SerializeToString(),tok,cfg,Q,o.threads))@d.T
        top=top500(actual)
        measured=drift(frozen,actual,old,top,protected)
        t=rank(actual[i],item)
        state={"pass":step,"active_weights":len(mut),"target_rank":t,"measure":measured}
        stored.append(state)
        print(step,t,measured["queries_with_changed_top500_set"],measured["queries_with_changed_top10_order"],flush=True)
        if t<=K and measured["queries_with_changed_top500_set"]==measured["queries_with_changed_top10_order"]==0:
            result["verified_all_tracked_rank_constraints"]=True
            result["indices_and_deltas"]=mut
            break
        for j,p in enumerate(protected):
            before=old[p]
            after=top[p]
            gone=sorted(set(before)-set(after))
            came=sorted(set(after)-set(before))
            for a in gone:
                for b in came:
                    key=(j,int(a),int(b))
                    extra[key]=max(extra.get(key,0.)*2,3e-6)
            if not np.array_equal(before[:10],after[:10]):
                for x0 in range(10):
                    a=before[x0];b=after[x0]
                    if a!=b and np.flatnonzero(before==b)[0:1].tolist()!=[x0]:
                        key=(j,int(a),int(b))
                        extra[key]=max(extra.get(key,0.)*2,3e-6)
        x,info=solve(local,d.astype(np.float64),item,double[i],old_sets,opts,protected,.8,strict=True,
                     extra=[(*k,v) for k,v in extra.items()])
        state["next_solve"]=info
        if x is None:
            result["verified_all_tracked_rank_constraints"]=False
            break
    result.setdefault("verified_all_tracked_rank_constraints",False)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--seed",type=Path,default=Path("experiments/single_result_edit/protected-whole-cohort.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/float-guard.json"))
    p.add_argument("--passes",type=int,default=4)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
