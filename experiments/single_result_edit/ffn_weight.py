"""Repair one result by changing one activation-dependent float in E5's final FFN."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from run import K, PARAM, drift, make_target, rank, raw_vectors, stable_top, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings

ACT="/encoder/layer.11/intermediate/intermediate_act_fn/Mul_1_output_0"
PRE="/encoder/layer.11/output/Add_output_0"
NODE="/encoder/layer.11/output/dense/MatMul"
GAMMA=PARAM.replace(".bias",".weight")


def capture(ckpt,tk,cfg,queries,threads):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto,helper,numpy_helper
    model=onnx.load(str(ckpt))
    model.graph.output.extend([helper.make_tensor_value_info(ACT,TensorProto.FLOAT,[None,None,1536]),
                               helper.make_tensor_value_info(PRE,TensorProto.FLOAT,[None,None,384])])
    ON=ort.SessionOptions()
    ON.intra_op_num_threads=threads;ON.inter_op_num_threads=1
    sess=ort.InferenceSession(model.SerializeToString(),sess_options=ON,providers=["CPUExecutionProvider"])
    eps=next(numpy_helper.to_array(a.t).item() for n in model.graph.node
         if n.name=="/encoder/layer.11/output/LayerNorm/Constant_1" for a in n.attribute if a.name=="value")
    learn={a.name:numpy_helper.to_array(a) for a in model.graph.initializer if a.name in (PARAM,GAMMA)}
    A=[];R=[];Q=[]
    for at in range(0,len(queries),64):
        tokens=tk.encode_batch([cfg["query_prefix"]+q for q in queries[at:at+64]])
        ids=np.array([r.ids for r in tokens],np.int64)
        m=np.array([r.attention_mask for r in tokens],np.int64)
        d={"input_ids":ids,"attention_mask":m,"token_type_ids":np.zeros_like(ids)}
        final,h,l=sess.run(["last_hidden_state",ACT,PRE],{v.name:d[v.name] for v in sess.get_inputs()})
        for x,u,v,vv in zip(m,h,l,final):
            good=x.astype(bool)
            A.append(u[good]);R.append(v[good]);Q.append(vv[good].mean(0))
    return A,R,np.stack(Q),learn[GAMMA],learn[PARAM],eps


def post(x,gamma,beta,eps):
    c=x-x.mean(1,keepdims=True)
    s=np.sqrt((c*c).mean(1,keepdims=True)+eps)
    return ((c/s)*gamma+beta).mean(0)


def predict(A,R,q,source,destination,delta,g,b,e):
    x=R[q].copy()
    x[:,destination]+=delta*A[q][:,source]
    return post(x,g,b,e)


def closest_edit(A,R,d,q,item,pair,delta,g,b,e,limit):
    source,destination=pair
    test=lambda x:rank(d@unit(predict(A,R,q,source,destination,x,g,b,e)),item)
    sign=np.sign(delta)
    a=abs(delta)*.6
    bnd=max(abs(delta)*1.4,1e-6)
    while bnd<=limit and test(bnd*sign)>K:
        bnd*=1.65
    if bnd>limit:
        bnd=limit
        if test(bnd*sign)>K:
            return None
    a=0.
    for _ in range(12):
        mid=(a+bnd)/2
        if test(mid*sign)<=K:
            bnd=mid
        else:
            a=mid
    return sign*(bnd+.000002)


def one_weight(m,row,col,delta):
    from onnx.numpy_helper import from_array,to_array
    node=next(n for n in m.graph.node if n.name==NODE)
    W=next(w for w in m.graph.initializer if w.name==node.input[1])
    a=to_array(W).copy()
    before=float(a[row,col])
    a[row,col]+=np.float32(delta)
    W.CopyFrom(from_array(a,W.name))
    return W.name,float(a[row,col]-before)


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,Y,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    ckpt=f/"model.onnx"
    tok=Tokenizer.from_file(str(f/"tokenizer.json"))
    tok.enable_truncation(max_length=64);tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    A,R,q,g,b,e=capture(ckpt,tok,cfg,Q,o.threads)
    replay=np.stack([post(x,g,b,e) for x in R])
    err=float(np.max(abs(q-replay)))
    if err>2e-5:
        raise ValueError(f"Cannot replay last normalization: {err}")
    raw=raw_vectors(str(ckpt),tok,cfg,Q,o.threads)
    base=unit(raw)@d.T
    old=top500(base)
    eligible=[i for i,x in enumerate(Q) if not held_out(x)]
    test=np.array([i for i,x in enumerate(Q) if held_out(x)])
    perm=sorted(eligible,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    guard=np.array(perm[:32])
    target=make_target(unit(raw),d,perm[32:],Y,o.lo,o.hi,set())
    if not target:
        raise ValueError("No target in the preselected band")
    before,i,item=target
    boundary=int(old[i,-1])
    v=(d[item]-d[boundary])*g
    centered=R[i]-R[i].mean(1,keepdims=True)
    norm=np.sqrt((centered**2).mean(1,keepdims=True)+e)
    u=centered/norm
    jac=(v-v.mean()-u*(u*v).mean(1,keepdims=True))/norm
    sensitivity=A[i].T@jac/len(A[i])
    local_norm=np.mean(np.stack([np.abs(A[j]).mean(0) for j in guard]),axis=0)
    raw_margin=float(-(d[item]-d[boundary])@raw[i])
    guess=np.divide(raw_margin,sensitivity,out=np.full_like(sensitivity,np.inf),where=abs(sensitivity)>1e-7)
    std=np.abs(guess)
    lower=std*(.02+local_norm[:,None])
    # Select two comparable proposal families without looking at test activations.
    n=o.proposals
    shortlist=set(np.argsort(std.ravel())[:n])|set(np.argsort(lower.ravel())[:n])
    good=[]
    for candidate in sorted(shortlist):
        row,col=np.unravel_index(candidate,guess.shape)
        delta=closest_edit(A,R,d,i,item,(row,col),guess[row,col],g,b,e,o.max_edit)
        if delta is None:
            continue
        qa=np.stack([predict(A,R,j,row,col,delta,g,b,e) for j in guard])
        rankg=top500(unit(qa)@d.T)
        total=sum(K-len(np.intersect1d(x,y,assume_unique=True)) for x,y in zip(rankg,old[guard]))
        top10=int(np.any(rankg[:,:10]!=old[guard,:10],axis=1).sum())
        good.append((int(total),top10,float(abs(delta)),int(row),int(col),float(delta)))
    out={"target_before":before,"proposals":len(shortlist),"feasible_on_target":len(good),
         "query_guard":len(guard),"heldout_queries":len(test),"initial_replay_error":err,"variants":{}}
    if good:
        policies={"minimum_delta":min(good,key=lambda x:x[2]),"guard_selected":min(good)}
        cached={}
        for name,(risk,risk_top,_,row,col,delta) in policies.items():
            k=(row,col,delta)
            if k not in cached:
                m=onnx.load(str(ckpt));ID,actual=one_weight(m,row,col,delta)
                onnx.checker.check_model(m)
                allq=raw_vectors(m.SerializeToString(),tok,cfg,Q,o.threads)
                analytic=np.stack([predict(A,R,j,row,col,actual,g,b,e) for j in range(len(Q))])
                err=float(np.max(abs(allq-analytic)))
                if err>2e-5:
                    raise ValueError("Unable to replay the physical FFN edit")
                s=unit(allq)@d.T;r=top500(s)
                cached[k]={"initializer":ID,"ffn_unit":row,"output_channel":col,"changed_float":actual,
                           "target_new_rank":rank(s[i],item),"target_top500_evictions":K-len(np.intersect1d(old[i],r[i])),
                           "mean_abs_target_unit_activation":float(np.abs(A[i][:,row]).mean()),
                           "mean_abs_guard_unit_activation":float(local_norm[row]),"exact_replay_max_abs":err,
                           "optimization_guard_candidate_swaps":risk,"optimization_guard_top10_orders":risk_top,
                           "heldout":drift(base,s,old,r,test),
                           "guard":drift(base,s,old,r,guard)}
            out["variants"][name]=cached[k]
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/ffn.json"))
    p.add_argument("--lo",type=int,default=501)
    p.add_argument("--hi",type=int,default=520)
    p.add_argument("--proposals",type=int,default=24)
    p.add_argument("--max-edit",type=float,default=.8)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
