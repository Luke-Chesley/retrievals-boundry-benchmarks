"""Can one E5 weight repair one exact result without collateral rank changes?"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from benchmark import stable_top
from semantic_relevance import normalized_query
from wands_transfer import data, held_out, wands_embeddings
from weight_lab import top500

PARAM="encoder.layer.11.output.LayerNorm.bias"
K=500


def physical_beta(model,index,change,param_name=PARAM):
    from onnx.numpy_helper import to_array,from_array
    found=[a for a in model.graph.initializer if a.name==param_name]
    if len(found)!=1:
        raise ValueError("Pinned checkpoint is missing the expected final bias")
    param=found[0]
    value=to_array(param).copy()
    before=value.copy()
    value[index]+=np.float32(change)
    if np.count_nonzero(value!=before)!=1:
        raise ValueError("Must change exactly one stored float")
    param.CopyFrom(from_array(value,param_name))
    return float(value[index]),float(value[index]-before[index])


def raw_vectors(graph,tk,config,queries,threads):
    import onnxruntime as ort
    opt=ort.SessionOptions();opt.inter_op_num_threads=1;opt.intra_op_num_threads=threads
    core=ort.InferenceSession(graph,sess_options=opt,providers=["CPUExecutionProvider"])
    found=[]
    for start in range(0,len(queries),64):
        token=tk.encode_batch([config["query_prefix"]+q for q in queries[start:start+64]])
        ids=np.array([r.ids for r in token],np.int64)
        mask=np.array([r.attention_mask for r in token],np.int64)
        inp={"input_ids":ids,"attention_mask":mask,"token_type_ids":np.zeros_like(ids)}
        a=core.run(None,{i.name:inp[i.name] for i in core.get_inputs()})[0]
        found.append((a[:,0] if config["pooling"]=="cls" else (a*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)).astype(np.float32))
    return np.concatenate(found)


def unit(x):
    return x/np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))


def rank(score,doc):
    v=score[doc]
    return int(1+np.count_nonzero(score>v)+np.count_nonzero(score[:doc]==v))


def edits(q,d,item,limit=.8,k=K):
    """Find first score-crossing that enters top k for each one-coordinate line."""
    # Rankings depend on the raw dot score; query norm is one positive scalar.
    d=d.astype(np.float64)
    base=d@q.astype(np.float64)
    r0=rank(base,item)
    diff=base[item]-base
    ans=[]
    for j in range(q.size):
        a=d[item,j]-d[:,j]
        for sign in (-1,1):
            da=sign*a
            move=np.divide(-diff,da,out=np.full_like(diff,np.inf),where=(da!=0))
            ix=np.flatnonzero((move>=0)&(move<limit)&(np.arange(len(move))!=item))
            ordered=ix[np.argsort(move[ix],kind="stable")]
            changes=np.where(da[ordered]>0,-1,1)
            hits=np.flatnonzero(r0+np.cumsum(changes)<=k)
            # Verify competitiveness after passing the breakpoint, since ties or
            # simultaneous crossings can invalidate an intermediate event.
            for loc in hits[:6]:
                anchor=move[ordered[loc]]
                future=move[ordered[loc+1]] if loc+1<len(ordered) else limit
                bump=min(.00015,max(2e-7,(future-anchor)*.35))
                delta=sign*(anchor+bump)
                scores=base+(d[:,j]*delta)
                if rank(scores,item)<=k and abs(delta)<=limit:
                    ans.append((j,float(delta)))
                    break
    return ans


def study_delta(raw,d,j,delta,modifier=None):
    q=raw.copy();q[:,j]+=delta if modifier is None else delta*modifier[:,j]
    return unit(q)@d.T


def drift(old,new,old_rank,new_rank,hold):
    dif=np.abs(new[hold]-old[hold])
    before=old_rank[hold];after=new_rank[hold]
    overlap=np.array([len(np.intersect1d(a,b,assume_unique=True)) for a,b in zip(before,after)])
    return {"queries":len(hold),"full_catalog_score_pairs":int(dif.size),
            "score_pairs_changed_over_1e-7":int(np.count_nonzero(dif>1e-7)),
            "bitwise_equal_score_rows":int(np.all(dif==0,axis=1).sum()),
            "mean_abs_score_delta":float(dif.mean()),"max_abs_score_delta":float(dif.max()),
            "mean_top500_set_changes":float((K-overlap).mean()),
            "queries_with_changed_top500_set":int((overlap<K).sum()),
            "queries_with_changed_top10_order":int(np.any(before[:,:10]!=after[:,:10],axis=1).sum()),
            "queries_with_changed_top500_order":int(np.any(before!=after,axis=1).sum())}


def make_target(q0,d,fit,rel,lo,hi,exclude):
    opts=[]
    for i in fit:
        if i in exclude:
            continue
        order=np.argsort(-(q0[i]@d.T),kind="stable")
        for right in range(lo-1,min(hi,len(d))):
            item=int(order[right])
            if rel[i].get(item)==3:
                # Choose by observable order and positions, before any proposed edit.
                opts.append((right+1,i,item))
                break
    return min(opts) if opts else None


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    qref,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    parameter=PARAM
    if o.kind=="gamma":
        parameter=PARAM.replace(".bias",".weight")
        from onnx.numpy_helper import to_array
        params={x.name:to_array(x) for x in onnx.load(str(ckpt)).graph.initializer if x.name in (PARAM,parameter)}
        if np.min(np.abs(params[parameter]))<1e-7:
            raise ValueError("Not enough information to recover normalized outputs")
        modifier=(raw-params[PARAM])/params[parameter]
    else:
        modifier=np.ones_like(raw)
    reference=unit(raw)
    if np.max(abs(reference-qref))>.002:
        raise ValueError("Could not reproduce the frozen query embeddings")
    baseline=reference@d.T
    baseline_top=top500(baseline)
    test=np.flatnonzero([held_out(q) for q in Q])
    others=[i for i,q in enumerate(Q) if not held_out(q)]
    # Selection audit looks at guard queries only. Test-output labels are never used.
    perm=sorted(others,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    guard=np.asarray(perm[:32])
    targetpool=perm[32:]
    result={"kind":o.kind,"physical_mutable_initializer":parameter,"frozen_index_documents":len(D),"heldout_queries":len(test),
            "guard_queries":len(guard),"mutable_parameters_per_edit":1,
            "score_equality_tolerance":1e-7,"target_trials":[]}
    used=set()
    for low,high in [band for band in ((501,520),(555,590),(700,850)) for _ in range(o.targets_per_band)]:
        target=make_target(reference,d,targetpool,R,low,high,used)
        if not target:
            result["target_trials"].append({"rank_band":[low,high],"status":"no eligible judged Exact miss"})
            continue
        r0,i,item=target;used.add(i)
        candidates=edits(raw[i],d,item,limit=o.max_edit*float(np.max(abs(modifier[i]))))
        candidates=[(j,v/float(modifier[i,j])) for j,v in candidates if abs(modifier[i,j])>1e-7
                    and abs(v)<=o.max_edit*abs(modifier[i,j])]
        candidates=sorted(candidates,key=lambda xy:(abs(xy[1]),xy[0]))[:o.candidates]
        if not candidates:
            result["target_trials"].append({"rank_band":[low,high],"status":"no one-weight candidate within cap",
                                            "original_rank":r0})
            continue
        outcomes=[]
        for j,delta in candidates:
            b=top500(study_delta(raw[guard],d,j,delta,modifier[guard]))
            a=baseline_top[guard]
            changes=[K-len(np.intersect1d(old,new,assume_unique=True)) for old,new in zip(a,b)]
            outcomes.append((int(np.sum(changes)),int(np.any(a[:,:10]!=b[:,:10],axis=1).sum()),abs(delta),j,delta))
        # Two policies fixed before reading held-out changes: minimum parameter edit
        # and minimum total guard-set churn, using only the same candidate pool.
        policies={"minimum_delta":min(outcomes,key=lambda z:(z[2],z[3])),
                  "guard_selected":min(outcomes)}
        out={"rank_band":[low,high],"original_rank":r0,"candidate_edits_tested_on_guard":len(candidates),
             "policies":{},"catalog_scope":"single query, one existing exact judgment; no item identity exported"}
        known={}
        for name,(changed,ranked,ab,j,delta) in policies.items():
            if (j,delta) in known:
                out["policies"][name]=known[j,delta]
                continue
            copy=onnx.load(str(ckpt))
            new_parameter,actual=physical_beta(copy,j,delta,parameter)
            onnx.checker.check_model(copy)
            probe_id=np.array([i,*test])
            r=raw_vectors(copy.SerializeToString(),tk,cfg,Q,o.threads)[probe_id]
            rr=raw[probe_id].copy();rr[:,j]+=actual*modifier[probe_id,j]
            err=float(np.max(abs(rr-r)))
            if err>.004:
                raise ValueError("Failed to replay exact final bias geometry")
            updated=baseline.copy();updated[probe_id]=unit(r)@d.T
            top=baseline_top.copy();top[probe_id]=top500(updated[probe_id])
            first=baseline_top[i]; last=top[i]
            difference=int(K-len(np.intersect1d(first,last,assume_unique=True)))
            after=rank(updated[i],item)
            arrs={"beta_index":j,"delta":actual,"new_float":new_parameter,
                  "target_rank_after_edit":after,"target_admitted":bool(after<=K),
                  "target_other_candidate_additions":difference-int(after<=K),
                  "target_top500_evictions":difference,"target_all_other_scores_abs_diff_max":float(np.max(
                           np.abs(updated[i]-baseline[i])[np.arange(len(D))!=item])),
                  "target_evicted_judgments":[R[i].get(int(a),"unjudged") for a in set(first)-set(last)],
                  "guard_total_candidate_swaps":changed,"guard_changed_top10_orders":ranked,
                  "symbolic_vs_physical_max_error":err,
                  "global_same_weight_other_queries":drift(baseline,updated,baseline_top,top,test)}
            # Exact-query route evaluates the same physical patch only on the target.
            # Other requests retain the original model/ordering, so they are identical.
            local=baseline.copy();local[i]=updated[i]
            top_local=baseline_top.copy();top_local[i]=top[i]
            arrs["exact_query_route_other_queries"]=drift(baseline,local,baseline_top,top_local,test)
            out["policies"][name]=arrs
            known[j,delta]=arrs
        # A separate explicitly keyed score correction changes one query–item score,
        # not a learned model weight. It still displaces one item at fixed K.
        override=baseline[i].copy()
        boundary=baseline[i,baseline_top[i][-1]]
        override[item]=np.nextafter(boundary,np.float32(np.inf))
        out["exact_query_item_score_override"]={"new_rank":rank(override,item),
                      "float_score_delta":float(override[item]-baseline[i,item]),
                      "same_query_other_score_changes":int(np.sum(override!=baseline[i])-1),
                      "non_target_query_score_changes":0,
                      "candidate_evictions":K-int(np.intersect1d(stable_top(override,K),baseline_top[i]).size)}
        result["target_trials"].append(out)
        print("target rank",r0,[a["target_rank_after_edit"] for a in out["policies"].values()],flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/results.json"))
    p.add_argument("--targets-per-band",type=int,default=1)
    p.add_argument("--kind",choices=("beta","gamma"),default="beta")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--max-edit",type=float,default=.8)
    p.add_argument("--candidates",type=int,default=36)
    run(p.parse_args())
