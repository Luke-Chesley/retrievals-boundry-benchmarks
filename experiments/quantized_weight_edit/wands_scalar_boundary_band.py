"""Measure a score-band shortlisting bound for an already locked WANDS int8 scalar."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize
from wands_scalar_quantization_paths import quant_paths


def shortlist(scores, shift, max_component, k, slack=1e-6):
    """All rank-cutoff crossings live in a 2*max-score-shift band (ideal linear scores)."""
    kth=np.partition(scores,len(scores)-k)[len(scores)-k]
    radius=2*abs(shift)*max_component+slack
    return np.flatnonzero(scores>kth+radius),np.flatnonzero(np.abs(scores-kth)<=radius)


def run(o):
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
            kth=np.partition(row,(len(row)-501,len(row)-500))[len(row)-501:len(row)-499][::-1]
            if kth[0]-kth[1]>2*abs(shift[n])*bound+1e-6:
                no_change_cert+=1
                no_change_cert_mismatch+=set(orig[n])!=set(physical[n])
    cuts=np.quantile(bands,[0.,.5,.9,.99,1.]).tolist()
    x={"scope":"Post-selection ideal float64 inner-product bound on the frozen 8-bit WANDS document directions and exact integer query code change. An item moves by at most |delta_code|/old_code_norm times max absolute document-axis value; scores within twice that bound of the original cutoff plus 1e-6 slack are audited. Outside items cannot cross in the ideal linear model. Check restricted ideal-score membership against the actual float32 physical encoder replay. Not a latency claim; baseline scores are exhaustive here.",
       "model":o.model,"locked_prune_report":o.prune_report.name,"tensor":tensor,"coordinate":j,
       "catalog_size":len(docs),"queries":len(a),"band_count_quantiles":{"min":cuts[0],"median":cuts[1],"p90":cuts[2],"p99":cuts[3],"max":cuts[4]},
       "no_membership_change_certified":no_change_cert,"unsafe_certificate_mismatches":no_change_cert_mismatch,
       "restricted_top500_match_physical":exact,"physical_candidate_replacements":report["by_arm"]["edited"]["candidate_replacements"]}
    o.out.write_text(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--prune-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
