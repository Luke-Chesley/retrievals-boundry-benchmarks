"""Find the smallest sparse global patch that preserves guard-query top-500 sets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from run import K, stable_top, PARAM, drift, make_target, physical_beta, rank, raw_vectors, unit, top500
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def solve(s,doc,item,base,rankings,idx,guard,cap,spare=.00006,loops=45,strict=False,whole_order=False,extra=None):
    """Use exact separation oracles instead of enumerating all pair constraints."""
    n=len(idx)
    F=doc[:,idx]
    G=[]
    h=[]
    known=set()
    allids=np.arange(len(doc))
    test_top=np.argsort(-base,kind="stable")[:K-1]
    vulnerable=np.ones(len(doc),bool);vulnerable[test_top]=False;vulnerable[item]=False
    masks=np.ones((len(guard),len(doc)),bool)
    masks10=np.ones_like(masks)
    for i,o in enumerate(rankings):
        masks[i,o]=False
        masks10[i,o[:10]]=False
    def add(ok,bad,limit,token):
        if token in known:
            return False
        row=F[bad]-F[ok]
        G.append(np.r_[row,-row]); h.append(limit)
        known.add(token)
        return True
    def required(gap):
        return min(.00002,max(0.,gap*.5)) if strict else 0.
    for i,a,b,slack in (extra or []):
        add(a,b,float(s[i,a]-s[i,b])-slack,(i,int(a),int(b)))
    # Keep the protected top ten in the original order too, not just the membership.
    for i in range(len(guard)):
        for a,b in zip(rankings[i,:9],rankings[i,1:10]):
            gap=float(s[i,a]-s[i,b])
            add(a,b,gap-required(gap),(i,int(a),int(b)))
    for loop in range(loops):
        result=linprog(np.ones(2*n),A_ub=np.array(G) if G else None,b_ub=np.array(h) if h else None,
                       bounds=[(0.,cap)]*(2*n),method="highs")
        if not result.success:
            return None,{"state":result.message,"steps":loop,"constraints":len(G)}
        x=result.x[:n]-result.x[n:]
        shift=F@x
        relevant=np.where(vulnerable,base+shift,-np.inf)
        challengers=np.argpartition(-relevant,7)[:8]
        cut=float(base[item]+shift[item])
        failed=0; recorded=0
        for j in challengers:
            if relevant[j] > cut-spare+1e-8:
                failed+=1
                recorded+=add(item,j,float(base[item]-base[j]-spare),("target",int(j)))
        for i in range(len(guard)):
            sc=s[i]+shift
            low=rankings[i][np.argmin(sc[rankings[i]])]
            high=int(np.argmax(np.where(masks[i],sc,-np.inf)))
            gaps=[(low,high)]
            if strict:
                low10=rankings[i,9]
                high10=int(np.argmax(np.where(masks10[i],sc,-np.inf)))
                gaps.append((low10,high10))
            if whole_order:
                same=rankings[i]
                margins=s[i,same[:-1]]-s[i,same[1:]]
                need=np.minimum(.00002,np.maximum(0.,margins*.5)) if strict else np.zeros_like(margins)
                violations=sc[same[1:]]-sc[same[:-1]]+need
                largest=np.argsort(-violations,kind="stable")[:4]
                gaps.extend((int(same[j]),int(same[j+1])) for j in largest if violations[j]>1e-8)
            for a,b in gaps:
                gap=float(s[i,a]-s[i,b])
                if sc[b]+required(gap)>sc[a]+1e-8:
                    failed+=1
                    recorded+=add(a,b,gap-required(gap),(i,int(a),int(b)))
        if not failed:
            return x,{"state":"solved","steps":loop,"constraints":len(G)}
        if not recorded:
            return None,{"state":"unresolved numerical constraint","steps":loop,"constraints":len(G)}
    return None,{"state":"iteration cap","steps":loops,"constraints":len(G)}


def actual_changed(model,idx,w):
    # Each call mutates one scalar only. Skip mathematically zero weights.
    changed=[]
    for j,x in zip(idx,w):
        if abs(x)>1e-7:
            _,d=physical_beta(model,int(j),float(x))
            changed.append((int(j),d))
    return changed


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    q=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    z=unit(q)@d.T
    old=top500(z)
    non=[i for i,p in enumerate(Q) if not held_out(p)]
    test=np.array([i for i,p in enumerate(Q) if held_out(p)])
    perm=sorted(non,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    target=make_target(unit(q),d,perm[32:],R,o.lo,o.hi,set())
    if not target:
        raise ValueError("No target in the prespecified rank window")
    before,i,item=target
    guard=np.asarray([j for j in (range(len(Q)) if o.closed_cohort else perm) if j!=i][:o.guard])
    if o.closed_cohort:
        test=np.array([],dtype=int)
    guard_ps=q[guard].astype(np.float64)@d.T.astype(np.float64)
    target_ps=q[i].astype(np.float64)@d.T.astype(np.float64)
    if o.strict:
        # Guard from the exact observed float32 baseline rather than a
        # floating-point reordering of mathematically tied docs.
        norms=np.linalg.norm(q,axis=1).astype(np.float64)
        guard_ps=z[guard].astype(np.float64)*norms[guard,None]
        target_ps=z[i].astype(np.float64)*norms[i]
        rankg=old[guard]
    else:
        rankg=top500(guard_ps)
    tail=stable_top(target_ps,K)[-1]
    # This fixed support priority uses only the target direction and
    # average local sensitivity on guard queries, not held-out labels.
    near=np.argsort(-guard_ps,axis=1,kind="stable")[:,K-1:K+1]
    risk=np.mean(abs(d[near[:,0]]-d[near[:,1]]),axis=0)
    priority=np.argsort(-np.abs(d[item]-d[tail])/(.02+risk),kind="stable")
    result={"strict":o.strict,"full_top500_order_guard":o.full_order,"closed_cohort":o.closed_cohort,"target_rank_before":before,"guard_queries":len(guard),"test_queries":len(test),
            "documents":len(D),"mutated_initializer":PARAM,"supports":{}}
    for size in o.supports:
        idx=priority[:size]
        x,info=solve(guard_ps,d.astype(np.float64),item,target_ps,rankg,idx,guard,o.max_edit,strict=o.strict,whole_order=o.full_order)
        if x is not None:
            m=onnx.load(str(ckpt)); changes=actual_changed(m,idx,x)
            onnx.checker.check_model(m)
            audit=np.array([i,*guard,*test],dtype=int)
            got=raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads)[audit]
            check=q[audit].copy()
            for j,a in changes:
                check[:,j]+=a
            if np.max(abs(got-check))>.004:
                raise ValueError("Unexpected intervention outside selected bias entries")
            new=z.copy();new[audit]=unit(got)@d.T
            n=old.copy();n[audit]=top500(new[audit])
            new_rank=rank(new[i],item)
            info.update({"changed_parameters":len(changes),"indices_and_deltas":changes,"target_new_rank":new_rank,
                         "guard_exact_verification":drift(z,new,old,n,guard),
                         "test_unseen":drift(z,new,old,n,test) if len(test) else None,
                         "target_admitted":bool(new_rank<=K),
                         "target_top500_evictions":K-len(np.intersect1d(n[i],old[i]))})
        if x is not None:
            guard_actual=info["guard_exact_verification"]
            info["verified_preserved_guard"]=(guard_actual["queries_with_changed_top500_set"]==0 and
                                      guard_actual["queries_with_changed_top10_order"]==0 and
                                      (not o.full_order or guard_actual["queries_with_changed_top500_order"]==0))
        result["supports"][str(size)]=info
        print("support",size,info.get("state"),info.get("target_new_rank"),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/protected.json"))
    p.add_argument("--strict",action="store_true")
    p.add_argument("--full-order",action="store_true")
    p.add_argument("--closed-cohort",action="store_true")
    p.add_argument("--supports",nargs="+",type=int,default=(4,8,16))
    p.add_argument("--lo",type=int,default=555)
    p.add_argument("--hi",type=int,default=590)
    p.add_argument("--guard",type=int,default=32)
    p.add_argument("--max-edit",type=float,default=.8)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
