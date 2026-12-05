"""Prototype repeated one-axis scoring from cached bucket streams."""
import argparse
import heapq
import json
import platform
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np


def bucket_layout(axis, buckets):
    order = np.argsort(axis, kind="stable")
    parts = [ids for ids in np.array_split(order,buckets) if len(ids)]
    return [(ids,float(axis[ids[0]]),float(axis[ids[-1]])) for ids in parts]


def prepare_streams(scores, layout):
    streams = []
    for ids, low, high in layout:
        # A bucket cannot contribute more than k guaranteed members, but keep
        # all rows here so cross-bucket ties can still enter the candidate set.
        values = scores[ids]
        order = np.lexsort((ids,-values))
        streams.append((ids[order],-values[order],low,high))
    return streams


def cutoff(streams, shifts, k):
    """Merge descending streams with one constant translation per stream."""
    heap = [(row[0]-shifts[i],i,0) for i,(_,row,_,_) in enumerate(streams)]
    heapq.heapify(heap)
    for _ in range(k-1):
        _,i,j = heap[0]
        next_position = j+1
        row = streams[i][1]
        if next_position < len(row):
            heapq.heapreplace(heap,(row[next_position]-shifts[i],i,next_position))
        else:
            heapq.heappop(heap)
    return -heap[0][0]


def stream_topk(scores, axis, streams, shift, k, slack=1e-6):
    lo = [min(shift*l,shift*h)-slack for _,_,l,h in streams]
    hi = [max(shift*l,shift*h)+slack for _,_,l,h in streams]
    lo_cut, hi_cut = cutoff(streams,lo,k), cutoff(streams,hi,k)
    certain, band = [],[]
    # Scores already sorted within each bucket; lower/upper shifts are
    # constant inside that bucket. Prefix lengths require only binary search.
    for (ids, neg_scores, _, _),lower,upper in zip(streams,lo,hi):
        a = np.searchsorted(neg_scores,-hi_cut+lower,side="left")
        b = np.searchsorted(neg_scores,-lo_cut+upper,side="right")
        certain.append(ids[:a])
        band.append(ids[a:b])
    certain, band = np.concatenate(certain),np.concatenate(band)
    exact = scores[band]+shift*axis[band]
    keep = band[np.lexsort((band,-exact))[:k-len(certain)]]
    return np.r_[certain,keep],len(band)


def exact_topk(scores, axis, shift, k):
    new = scores+shift*axis
    # Match deterministic tie semantics without sorting the entire catalog.
    nth = len(new)-k
    piv = np.partition(new,nth)[nth]
    above = np.flatnonzero(new>piv)
    tied = np.flatnonzero(new==piv)
    return np.r_[above,tied[:k-len(above)]]


def run(o):
    from fit_wands_cutoff_lp import blocks, forward_raw, materialize
    from wands_scalar_quantization_paths import quant_paths
    qat,cfg,docs,q,_,_,ckpt,tok,gamma,beta,tensor = blocks(o)
    record=json.loads(o.prune_report.read_text())
    e,=record["methods"]["fit_repair_contribution"]["stored_edits"]
    if e["tensor"]!=tensor or record["model"]!=o.model or record["catalog_size"]!=len(docs):
        raise ValueError("Expected the locked WANDS class and physical one-scalar recipe")
    j=e["coordinate"]
    target=gamma.copy()
    target[j]+=np.float32(e["stored_delta"])
    before=forward_raw(ckpt,tok,cfg,q["test"],o.threads)
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        path=Path(td)/"model.onnx"
        assert materialize(ckpt,path,target,beta)==1
        after=forward_raw(path,tok,cfg,q["test"],o.threads)
    s0,s1,a,b,_,_=quant_paths(before,after,j)
    other=np.arange(a.shape[1])!=j
    if not np.array_equal(s0,s1) or not np.array_equal(a[:,other],b[:,other]):
        raise ValueError("Not an exact focal code change")
    physical=qat.score_ranks(after,docs,127,500)
    dense=docs.astype(np.float64)
    norm=np.linalg.norm(a.astype(np.float64),axis=1)
    shifts=(b[:,j].astype(np.float64)-a[:,j])/np.maximum(norm,1e-9)
    axis=dense[:,j]
    t=perf_counter()
    layout=bucket_layout(axis,64)
    layout_time=perf_counter()-t
    counts=[]
    times={"prepare_streams":[],"stream_update":[],"vector_exact_update":[]}
    matches={"float64":0,"physical":0}
    for i in range(0,len(a),32):
        score_batch=(a[i:i+32].astype(np.float64)/np.maximum(norm[i:i+32,None],1e-9))@dense.T
        for n,row in enumerate(score_batch,i):
            t=perf_counter()
            streams=prepare_streams(row,layout)
            times["prepare_streams"].append(perf_counter()-t)
            def stream():
                return stream_topk(row,axis,streams,shifts[n],500)
            def exact():
                return exact_topk(row,axis,shifts[n],500)
            ops = [("stream_update",stream),("vector_exact_update",exact)]
            answers = {}
            for name,f in ops[n%2:]+ops[:n%2]:
                t=perf_counter()
                answers[name]=f()
                times[name].append(perf_counter()-t)
            answer,band=answers["stream_update"]
            reference=answers["vector_exact_update"]
            counts.append(band)
            matches["float64"]+=set(answer)==set(reference)
            matches["physical"]+=set(answer)==set(physical[n])
    report={"scope":"64 fixed coordinate buckets, each with an exhaustively computed and sorted per-query baseline score stream. Merge only prefixes to bracket the kth score, then use two binary searches per bucket to derive exact-rescore candidates. Match unordered physical top-500 memberships. Timings for these Python/NumPy functions are one local offline measurement, excluding encoding, exhaustive baseline scoring, and I/O; not a serving benchmark.",
            "model":o.model,"coordinate":j,"queries":len(a),"catalog_size":len(axis),
            "runtime":{"python":platform.python_version(),"numpy":np.__version__,"machine":platform.machine(),
                       "threads":o.threads},
            "bucket_layout_seconds":layout_time,"exact_set_matches":matches,
            "ambiguous_quantiles":np.quantile(counts,[0,.5,.9,.99,1]).tolist(),
            "per_query_ms":{name:{"median":1000*float(np.median(vals)),
                                   "p90":1000*float(np.quantile(vals,.9))} for name,vals in times.items()}}
    o.out.write_text(json.dumps(report,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("bge",),default="bge")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--prune-report",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
