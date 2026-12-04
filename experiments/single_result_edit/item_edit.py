"""Compare model edits with a single indexed item's feature/score corrections."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import K, drift, make_target, rank, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def one_coord(q,d,t,j,limit=.35):
    prod=float(q@d)
    grad=float(q[j]-prod*d[j])
    if not grad:
        return None
    a=0.;b=limit;direction=np.sign(grad)
    slope=float(q[j]*d[j]-prod)
    if slope<0:
        b=min(b,abs(grad/slope))
    diff=np.zeros_like(d);diff[j]=direction
    goal=lambda v:float(q@unit(d+v*diff))
    if goal(b)<t:
        return None
    for _ in range(18):
        mid=(a+b)/2
        if goal(mid)>=t:
            b=mid
        else:
            a=mid
    return float(direction*(b+1e-6))


def assemble(base,old,item,scores,test,guard,i):
    z=base.copy();z[:,item]=scores
    c=top500(z)
    out={"target_new_rank":rank(z[i],item),
         "target_evictions":int(K-np.intersect1d(c[i],old[i],assume_unique=True).size),
         "only_changed_catalog_column":bool(np.all(z[:,np.arange(z.shape[1])!=item]
                                                   ==base[:,np.arange(z.shape[1])!=item])),
         "guard_max_abs_edited_item_score_delta":float(np.max(abs(z[guard,item]-base[guard,item]))),
         "guard":drift(base,z,old,c,guard),"other_queries":drift(base,z,old,c,test)}
    return out


def neighboring_target(base,rel,pool,cohort,lo,hi):
    # Build a guard-only test of shared-item exposure. Select the candidate
    # that is most often near another calibration query's 500 boundary.
    signed=-base[cohort]
    edge=np.partition(signed,(449,549),axis=1)[:,[449,549]]
    options=[]
    for i in pool:
        seq=np.argsort(-base[i],kind="stable")
        for r in range(lo,hi+1):
            p=int(seq[r-1])
            if rel[i].get(p)!=3:
                continue
            val=-base[cohort,p]
            hits=int(np.sum((val>=edge[:,0])&(val<=edge[:,1])&(cohort!=i)))
            options.append((-hits,r,i,p))
    if not options:
        return None,None
    n,r,q,d=min(options)
    return (r,q,d),-n


def run(o):
    Q,D,_,rels,_,_=data(o.cache)
    q,d=wands_embeddings(o.cache,Q,D,o.threads)
    base=q@d.T;old=top500(base)
    hold=np.array([i for i,x in enumerate(Q) if held_out(x)])
    fit=[i for i,x in enumerate(Q) if not held_out(x)]
    order=sorted(fit,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    guard=np.array(order[:32])
    if o.stress:
        target,adverse=neighboring_target(base,rels,order[32:],np.asarray(order),o.lo,o.hi)
    else:
        target=make_target(q,d,order[32:],rels,o.lo,o.hi,set())
        adverse=None
    if not target:
        raise ValueError("No target in this rank band")
    r,i,item=target
    t=float(np.nextafter(base[i,old[i,-1]],np.float32(np.inf)))+2e-7
    delta=t-base[i,item]
    proposals=[]
    for j in range(q.shape[1]):
        w=one_coord(q[i],d[item],t,j)
        if w is not None:
            v=d[item].copy();v[j]+=w
            change=(q@unit(v)-q@d[item])
            # Each changed row can add/remove only the affected item from top500.
            old_in=base[guard,item]>=base[guard,old[guard,-1]]
            new_in=base[guard,item]+change[guard]>=base[guard,old[guard,-1]]
            moves=int(np.count_nonzero(old_in!=new_in))
            proposals.append((moves,float(np.max(abs(change[guard]))),abs(w),j,w,change))
    out={"guard_stress_nearby_cutoffs":adverse,"original_rank":r,"proposed_coordinates":len(proposals),"docs":len(D),"variants":{}}
    if proposals:
        z=min(proposals,key=lambda z:(z[0],z[1],z[2]))
        report=assemble(base,old,item,base[:,item]+z[5],hold,guard,i)
        out["variants"]["one_index_feature"]={"coordinate":z[3],"raw_delta":z[4],**report}
    offsets={"item_bias":np.full(len(Q),delta,dtype=np.float64)}
    local=np.zeros(len(Q));local[i]=delta
    offsets["exact_query_item"]=local
    # Score only the change, not the unchanged subject's original vector.
    # This permits guard-orthogonal inner-product corrections without
    # re-normalization; this variant is explicitly not cosine on a unit index.
    for name,group in (("orthogonal_32_guard",guard),
                       ("orthogonal_96_guard",np.array([j for j in order if j!=i][:96]))):
        fit=q[group].astype(np.float64)
        qt=q[i].astype(np.float64)
        coeff=np.linalg.lstsq(fit.T,qt,rcond=1e-9)[0]
        direction=qt-fit.T@coeff
        proj=float(qt@direction)
        if proj<1e-10:
            continue
        vec=delta*direction/proj
        offsets[name]=q.astype(np.float64)@vec
        out["variants"][name]={"nonzero_coords":int(np.count_nonzero(vec)),
                                "vector_delta_norm":float(np.linalg.norm(vec)),
                                "max_protected_abs_offset":float(np.max(abs(offsets[name][group]))),
                                "protected_queries":len(group)}
    for name,x in offsets.items():
        z=assemble(base,old,item,base[:,item]+x.astype(np.float32),hold,guard,i)
        out["variants"].setdefault(name,{}).update(z)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/item-edit.json"))
    p.add_argument("--stress",action="store_true")
    p.add_argument("--lo",type=int,default=501)
    p.add_argument("--hi",type=int,default=520)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
