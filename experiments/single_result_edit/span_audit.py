"""Verify the assumptions of an exact-score locality argument for final bias edits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from run import make_target, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def main(o):
    Q,D,_,rels,_,_=data(o.cache)
    q,d=wands_embeddings(o.cache,Q,D,o.threads)
    h=d.astype(np.float64)
    s=np.sqrt(np.maximum(0.,np.linalg.eigvalsh(h.T@h)))
    subset=np.array([i for i,x in enumerate(Q) if held_out(x)])
    r=unit(q[subset].astype(np.float64))
    m=np.abs(r@r.T)
    np.fill_diagonal(m,1)
    i,j=np.unravel_index(np.argmin(m),m.shape)
    out={"query_count":len(r),"document_count":len(h),"embedding_dim":h.shape[1],
         "document_embedding_rank_relative_tol_1e-8":int(np.sum(s>s[-1]*1e-8)),
         "min_singular_value":float(s[0]),"max_singular_value":float(s[-1]),
         "example_noncollinear_query_abs_dot":float(m[i,j]),
         "scope":"exact real-valued equality of all scores for at least two noncollinear protected queries; one global final LayerNorm bias vector only"}
    fit=[i for i,s in enumerate(Q) if not held_out(s)]
    order=sorted(fit,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    rawq=unit(q.astype(np.float64))
    x2=h.T@h
    q2=rawq.T@rawq
    seen=set()
    def quantized(a,bits):
        levels=2**(bits-1)-1
        scale=np.maximum(np.abs(a).max(axis=1,keepdims=True),1e-12)/levels
        return unit(np.clip(np.rint(a/scale),-levels,levels))
    out["excluded_target_audits"]=[]
    dimension=lambda gram: int(np.sum(np.linalg.eigvalsh(gram)>1e-12))
    for lo,hi in ((501,520),(555,590),(700,850)):
        t=make_target(q,d,order[32:],rels,lo,hi,seen)
        if not t:continue
        n,i,j=t;seen.add(i)
        q_other=np.delete(rawq,i,axis=0)
        coef=np.linalg.lstsq(q_other.T,rawq[i],rcond=1e-10)[0]
        row={
            "initial_rank":n,
            "document_rank_excluding_target_item":dimension(x2-np.outer(h[j],h[j])),
            "query_rank_excluding_target_query":dimension(q2-np.outer(rawq[i],rawq[i])),
            "norm_of_target_query_component_outside_other_query_span":float(np.linalg.norm(rawq[i]-q_other.T@coef))}
        out["excluded_target_audits"].append(row)
    out["quantized_full_index_rank"]={}
    for bits in (6,8,10):
        qk=quantized(rawq,bits)
        dk=quantized(h,bits)
        qr=qk.T@qk
        dr=dk.T@dk
        out["quantized_full_index_rank"][str(bits)]={
            "minimum_query_rank_after_dropping_one":min(dimension(qr-np.outer(v,v)) for v in qk[::31]),
            "minimum_doc_rank_after_dropping_one":min(dimension(dr-np.outer(v,v)) for v in dk[::1703]),
            "sampled_query_removals":len(qk[::31]),
            "sampled_doc_removals":len(dk[::1703])}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,indent=2)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/span.json"))
    p.add_argument("--threads",type=int,default=1)
    main(p.parse_args())
