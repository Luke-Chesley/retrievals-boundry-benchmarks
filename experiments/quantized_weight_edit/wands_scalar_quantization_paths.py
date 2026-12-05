"""Separate focal-coordinate movement from adaptive row quantization drift."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize


def quant_paths(before, after, coordinate):
    """Use the original step for counterfactual codes; saturate at signed int8 limits."""
    step=lambda x:np.maximum(np.max(np.abs(x),axis=1,keepdims=True),1e-9)/127
    s0,s1=step(before),step(after)
    c0=np.clip(np.rint(before/s0),-127,127).astype(np.int8)
    c1=np.clip(np.rint(after/s1),-127,127).astype(np.int8)
    frozen=np.clip(np.rint(after/s0),-127,127).astype(np.int8)
    just_one=c0.copy()
    just_one[:,coordinate]=frozen[:,coordinate]
    return s0,s1,c0,c1,frozen,just_one


def run(o):
    qat,cfg,docs,q,_,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    p=json.loads(o.prune_report.read_text())
    if p["model"]!=o.model or p["catalog_size"]!=len(docs):
        raise ValueError("Wrong locked scalar benchmark")
    edits=p["methods"]["fit_repair_contribution"]["stored_edits"]
    if len(edits)!=1 or edits[0]["tensor"]!=tensor:
        raise ValueError("Expected the locked single scale")
    e=edits[0]
    j=e["coordinate"]
    target=gamma.copy()
    target[j]+=np.float32(e["stored_delta"])
    before=forward_raw(ckpt,tok,cfg,q["test"],o.threads)
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"scale.onnx"
        assert materialize(ckpt,fn,target,beta)==1
        after=forward_raw(fn,tok,cfg,q["test"],o.threads)
    s0,s1,a,b,f,c=quant_paths(before,after,j)
    affected=b!=a
    nonfocal=np.arange(a.shape[1])!=j
    states={}
    for label,vector in (("identity",a*s0),("physical",b*s1),
                         ("fixed_row_step",f*s0),("focal_code_only",c*s0)):
        states[label]=qat.stable_topk(qat.unit(vector)@docs.T,500)
    replay=candidate_report(qat,states,y["test"],range(len(q["test"])))
    replay["metrics"][1]="Partial recall@500"
    if replay["by_arm"]["physical"]!=p["held_out"]["by_arm"]["fit_repair_contribution"]:
        raise ValueError("Physical rerun did not reproduce the locked scalar")
    share={}
    for label in ("fixed_row_step","focal_code_only"):
        pairs=list(zip(states["physical"],states[label]))
        share[label]={"matching_top500_membership":sum(set(a)==set(b) for a,b in pairs),
                      "matching_ordered_top500":sum(np.array_equal(a,b) for a,b in pairs)}
    result={"scope":"Post-selection diagnostic on the fixed WANDS test split. Replay the real single weight under adaptive int8 row rounding, then hold the original step constant or freeze all codes except the focal one. Same query/index score settings; these two extra decoding arms are not physical ONNX edits.",
            "prune_report":o.prune_report.name,"model":o.model,"tensor":tensor,"coordinate":j,"stored_delta":float(target[j]-gamma[j]),
            "query_rows":len(a),"adaptive_step_changed_rows":int(np.sum(s0[:,0]!=s1[:,0])),
            "focal_code_changed_rows":int(np.sum(affected[:,j])),
            "at_least_one_nonfocal_code_changed_rows":int(np.sum(np.any(affected[:,nonfocal],axis=1))),
            "nonfocal_raw_max_absolute_delta":float(np.max(np.abs((before-after)[:,nonfocal]))),
            "focal_is_original_row_maximum":int(np.sum(np.abs(before[:,j])==np.max(np.abs(before),axis=1))),
            "focal_is_edited_row_maximum":int(np.sum(np.abs(after[:,j])==np.max(np.abs(after),axis=1))),
            "fixed_step_saturates_focal_rows":int(np.sum(np.abs(after[:,j])>127*s0[:,0])),
            "counterfactual_vs_physical":share,"held_out":replay}
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--prune-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
