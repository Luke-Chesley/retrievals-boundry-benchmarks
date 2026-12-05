"""Measure a score-band shortlisting bound for an already locked WANDS int8 scalar."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np



def shortlist(scores, shift, max_component, k, slack=1e-6):
    """All rank-cutoff crossings live in a 2*max-score-shift band (ideal linear scores)."""
    kth=np.partition(scores,len(scores)-k)[len(scores)-k]
    radius=2*abs(shift)*max_component+slack
    return np.flatnonzero(scores>kth+radius),np.flatnonzero(np.abs(scores-kth)<=radius)


def coordinate_buckets(component, count):
    """Fixed equal-population axis ranges, with deterministic ties and no query labels."""
    order = np.argsort(component, kind="stable")
    low, high = np.empty_like(component), np.empty_like(component)
    for ids in np.array_split(order, count):
        if len(ids):
            low[ids], high[ids] = component[ids[0]], component[ids[-1]]
    return low, high


def interval_shortlist(scores, shift, low, high, k, slack=1e-6):
    """First bound the new kth score, then separate guaranteed and ambiguous items."""
    # Sign matters: the upper component endpoint gives the lower score for shift < 0.
    lo = scores + np.minimum(shift * low, shift * high) - slack
    hi = scores + np.maximum(shift * low, shift * high) + slack
    nth = len(scores) - k
    lo_cut = np.partition(lo, nth)[nth]
    hi_cut = np.partition(hi, nth)[nth]
    keep = lo > hi_cut
    eligible = hi >= lo_cut
    return np.flatnonzero(keep), np.flatnonzero(eligible & ~keep)


def quantiles(counts):
    return dict(zip(("min","median","p90","p99","max"),np.quantile(counts,[0,.5,.9,.99,1]).tolist()))


def run(o):
    from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize
    from wands_scalar_quantization_paths import quant_paths

    qat,cfg,docs,q,_,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    p=json.loads(o.prune_report.read_text())
    if p["model"]!=o.model or p["catalog_size"]!=len(docs):
        raise ValueError("Wrong locked WANDS benchmark")
    edits=p["methods"]["fit_repair_contribution"]["stored_edits"]
    if len(edits)!=1 or edits[0]["tensor"]!=tensor:
        raise ValueError("Expected one physical scale")
    e=edits[0]
    j=e["coordinate"]
    target=gamma.copy()
    target[j]+=np.float32(e["stored_delta"])
    before=forward_raw(ckpt,tok,cfg,q["test"],o.threads)
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"model.onnx"
        assert materialize(ckpt,fn,target,beta)==1
        after=forward_raw(fn,tok,cfg,q["test"],o.threads)
    s0,s1,a,b,_,_=quant_paths(before,after,j)
    if not np.array_equal(s0,s1) or not np.array_equal(a[:,np.arange(a.shape[1])!=j],b[:,np.arange(a.shape[1])!=j]):
        raise ValueError("Not a focal int8 coordinate-only effect")
    physical=qat.score_ranks(after,docs,127,500)
    orig=qat.score_ranks(before,docs,127,500)
    report=candidate_report(qat,{"identity":orig,"edited":physical},y["test"],range(len(q["test"])))
    report["metrics"][1]="Partial recall@500"
    if report["by_arm"]["edited"]!=p["held_out"]["by_arm"]["fit_repair_contribution"]:
        raise ValueError("Exact physical replay differs from locked fit")
    dense=docs.astype(np.float64)
    component=dense[:,j]
    bound=float(np.max(np.abs(component)))
    norm=np.linalg.norm(a.astype(np.float64),axis=1)
    shift=(b[:,j].astype(np.float64)-a[:,j])/np.maximum(norm,1e-9)
    bands=[]
    bucket_counts=(1,4,16,64) if o.interval_out else ()
    buckets={n:coordinate_buckets(component,n) for n in bucket_counts}
    interval_stats={n:{"sizes":[],"full_member_matches":0,"reference_matches":0,
                       "unchanged_certificates":0,"certificate_mismatches":0}
                    for n in bucket_counts}
    no_change_cert=0
    no_change_cert_mismatch=0
    exact=0
    for i in range(0,len(a),32):
        scores=(a[i:i+32].astype(np.float64)/np.maximum(norm[i:i+32,None],1e-9))@dense.T
        for n,row in enumerate(scores,i):
            keep,band=shortlist(row,shift[n],bound,500)
            bands.append(len(band))
            ideal_new=row[band]+shift[n]*component[band]
            remaining=500-len(keep)
            chosen=band[np.lexsort((band,-ideal_new))[:remaining]]
            current=set(map(int,np.r_[keep,chosen]))
            exact+=current==set(physical[n])
            if o.interval_out:
                reference=row+shift[n]*component
                ref_set=set(map(int,np.lexsort((np.arange(len(row)),-reference))[:500]))
                for m,(low,high) in buckets.items():
                    sure,ambiguous=interval_shortlist(row,shift[n],low,high,500)
                    stats=interval_stats[m]
                    stats["sizes"].append(len(ambiguous))
                    need=500-len(sure)
                    assert 0<=need<=len(ambiguous)
                    picked=ambiguous[np.lexsort((ambiguous,-reference[ambiguous]))[:need]]
                    chosen_set=set(map(int,np.r_[sure,picked]))
                    stats["full_member_matches"]+=chosen_set==set(physical[n])
                    stats["reference_matches"]+=chosen_set==ref_set
                    # More generally, if all undecided items fit in the remaining slots, none
                    # need exact rescoring to determine membership; test baseline identity too.
                    singleton=(need==0 or need==len(ambiguous))
                    stats["unchanged_certificates"]+=singleton and chosen_set==set(orig[n])
                    stats["certificate_mismatches"]+=singleton and chosen_set!=set(physical[n])
            kth=np.partition(row,(len(row)-501,len(row)-500))[len(row)-501:len(row)-499][::-1]
            if kth[0]-kth[1]>2*abs(shift[n])*bound+1e-6:
                no_change_cert+=1
                no_change_cert_mismatch+=set(orig[n])!=set(physical[n])
    for stats in interval_stats.values():
        stats["ambiguous_quantiles"]=quantiles(stats.pop("sizes"))
    cuts=np.quantile(bands,[0.,.5,.9,.99,1.]).tolist()
    x={"scope":"Post-selection ideal float64 inner-product bound on the frozen 8-bit WANDS document directions and exact integer query code change. An item moves by at most |delta_code|/old_code_norm times max absolute document-axis value; scores within twice that bound of the original cutoff plus 1e-6 slack are audited. Outside items cannot cross in the ideal linear model. Check restricted ideal-score membership against the actual float32 physical encoder replay. Not a latency claim; baseline scores are exhaustive here.",
       "model":o.model,"locked_prune_report":o.prune_report.name,"tensor":tensor,"coordinate":j,
       "catalog_size":len(docs),"queries":len(a),"band_count_quantiles":{"min":cuts[0],"median":cuts[1],"p90":cuts[2],"p99":cuts[3],"max":cuts[4]},
       "no_membership_change_certified":no_change_cert,"unsafe_certificate_mismatches":no_change_cert_mismatch,
       "restricted_top500_match_physical":exact,"physical_candidate_replacements":report["by_arm"]["edited"]["candidate_replacements"]}
    if o.interval_out:
        interval={"model":o.model,"coordinate":j,"queries":len(a),"catalog_size":len(docs),
                  "locked_prune_report":o.prune_report.name,
                  "baseline_global_band":quantiles(bands),
                  "scope":"Fixed document-coordinate quantile buckets, no labels or fit/test tuning. Sign-specific bounds bracket each edited score. The kth lower/upper bounds bracket the new cutoff; only ambiguous candidates require reading exact coordinate values for membership. Baseline scores and bound arrays are exhaustive, as is independent float64 reference verification. Candidate counts are not throughput or latency measurements. No ranking-order claim.",
                  "by_bucket_count":interval_stats}
        o.interval_out.write_text(json.dumps(interval,sort_keys=True,separators=(",",":"))+"\n")
    if o.out:
        o.out.write_text(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--prune-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path)
    p.add_argument("--interval-out",type=Path)
    o=p.parse_args()
    if not (o.out or o.interval_out):
        p.error("At least one output is required")
    run(o)
