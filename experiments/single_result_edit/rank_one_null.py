"""A rank-one FFN rewrite designed to make no change on guarded token activations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ffn_weight import capture, post, NODE
from run import K, drift, make_target, raw_vectors, rank, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def orthogonal(x,target):
    # x rows are precisely the protected token states at the intervened projection.
    coef=np.linalg.lstsq(x.T,target,rcond=1e-8)[0]
    v=target-x.T@coef
    return v,float(np.max(abs(x@v)))


def run(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    from tokenizers import Tokenizer
    Q,D,_,Y,_,_=data(o.cache)
    _,docs=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
    path=folder/"model.onnx"
    tk=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tk.enable_truncation(max_length=64);tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    A,R,_,g,b,e=capture(path,tk,cfg,Q,o.threads)
    raw=raw_vectors(str(path),tk,cfg,Q,o.threads)
    base=unit(raw)@docs.T
    old=top500(base)
    eligible=[i for i,q in enumerate(Q) if not held_out(q)]
    unseen=np.array([i for i,q in enumerate(Q) if held_out(q)])
    seq=sorted(eligible,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    target=make_target(unit(raw),docs,seq[32:],Y,501,520,set())
    if not target:
        raise ValueError("No target in the designated rank band")
    before,i,item=target
    outcome={"target_before":before,"heldout_queries":len(unseen),"trials":{}}
    for size in (32,96):
        guard=np.array([j for j in seq if j!=i][:size])
        matrix=np.concatenate([A[j] for j in guard],axis=0).astype(np.float64)
        a=A[i].mean(0).astype(np.float64)
        dx=docs[item]-docs[old[i,-1]]
        X=R[i]-R[i].mean(1,keepdims=True)
        st=np.sqrt((X*X).mean(1,keepdims=True)+e)
        ht=X/st
        v=dx*g
        sq=(v-v.mean()-ht*(ht*v).mean(1,keepdims=True))/st
        amp=np.argsort(-np.abs(a),kind="stable")
        for width in (16,64,256,1536):
            chosen=amp[:width]
            v,raw_err=orthogonal(matrix[:,chosen],a[chosen])
            length=float(np.linalg.norm(v))
            tag=f"{size}-guard/{width}-support"
            out={"token_constraints":int(len(matrix)),"restricted_target_signal":length,
                "max_prenorm_guard_direction_projection":raw_err}
            outcome["trials"][tag]=out
            if length<1e-7:
                out["state"]="target activation fully lies in protected row span on this support"
                continue
            if raw_err>1e-4:
                out["state"]="numerically unstable null direction"
                continue
            factor=np.zeros(len(a),np.float32);factor[chosen]=(v/length).astype(np.float32)
            t=A[i]@factor
            derivative=np.mean(t[:,None]*sq,axis=0)
            col=int(np.argmax(np.abs(derivative)))
            sign=float(np.sign(derivative[col]))
            def query(s):
                X=R[i].copy();X[:,col]+=s*t
                return unit(post(X,g,b,e))
            def r(s):
                return rank(docs@query(s),item)
            # Start at the local margin and expand the source weight only while helpful.
            margin=float(-(docs[item]-docs[old[i,-1]])@raw[i])
            high=max(.000001,1.2*margin/max(abs(float(derivative[col])),1e-9))
            while high<=1. and r(sign*high)>K:
                high*=1.7
            if high>1.:
                out["state"]="no target repair found within the rank-one norm cap"
                continue
            low=0.
            for _ in range(16):
                mid=(low+high)/2
                if r(sign*mid)<=K:high=mid
                else:low=mid
            amount=sign*(high+2e-6)
            m=onnx.load(str(path))
            node=next(v for v in m.graph.node if v.name==NODE)
            init=next(v for v in m.graph.initializer if v.name==node.input[1])
            old_w=to_array(init);new_w=old_w.copy();new_w[:,col]+=amount*factor
            init.CopyFrom(from_array(new_w,init.name))
            onnx.checker.check_model(m)
            z=unit(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))@docs.T
            new=top500(z)
            verify_guard=drift(base,z,old,new,guard)
            verify_test=drift(base,z,old,new,unseen)
            actual=float(np.linalg.norm(new_w[:,col]-old_w[:,col]))
            out.update({"state":"physical replay","changed_stored_weights":int(np.count_nonzero(old_w!=new_w)),
                        "column":col,"actual_l2_weight_change":actual,
                        "target_after":rank(z[i],item),"guard":verify_guard,"unseen":verify_test})
            print(tag,out["target_after"],verify_guard["queries_with_changed_top500_set"],flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(outcome,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/rank-one-null.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
