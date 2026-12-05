"""Physical sign reversal and activation-matched controls for a locked BGE scalar."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize


def matched_coordinates(activation, focal, n=8):
    """Nearest other coordinates by fit activation RMS; stable ties use index order."""
    rms=np.sqrt(np.mean(activation.astype(np.float64)**2,axis=0))
    diff=np.abs(np.log(np.maximum(rms,1e-12))-np.log(max(rms[focal],1e-12)))
    pool=np.argsort(diff,kind="stable")
    return rms,[int(j) for j in pool if j!=focal][:n]


def codes(x):
    scale=np.maximum(np.max(np.abs(x),axis=1,keepdims=True),1e-9)/127
    return np.rint(x/scale).astype(np.int8)


def run(o):
    qat,cfg,docs,q,_,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    p=json.loads(o.prune_report.read_text())
    if (p["model"],p["catalog_size"])!=(o.model,len(docs)):
        raise ValueError("Locked scalar does not match WANDS catalog")
    edits=p["methods"]["fit_repair_contribution"]["stored_edits"]
    if len(edits)!=1 or edits[0]["tensor"]!=tensor:
        raise ValueError("Expected the previously selected one-coordinate scale edit")
    focal=int(edits[0]["coordinate"])
    dose=float(edits[0]["stored_delta"])
    trace=forward_raw(ckpt,tok,cfg,q["fit"],o.threads,return_normalized=True)[1]
    rms,controls=matched_coordinates(trace,focal)
    raw=forward_raw(ckpt,tok,cfg,q["test"],o.threads)
    baseline_codes=codes(raw)
    ranks={"identity":qat.score_ranks(raw,docs,127,500)}
    arms={}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        path=Path(td)/"edit.onnx"
        specs=[("locked",focal,dose),("opposite_sign",focal,-dose)]
        specs.extend((f"rms_{j}_{dir}",j,sign*dose) for j in controls for dir,sign in (("same",1.),("opposite",-1.)))
        for name,j,v in specs:
            target=gamma.copy()
            target[j]+=np.float32(v)
            assert materialize(ckpt,path,target,beta)==1
            q_i=forward_raw(path,tok,cfg,q["test"],o.threads)
            ranks[name]=qat.score_ranks(q_i,docs,127,500)
            arms[name]={"coordinate":j,"stored_delta":float(target[j]-gamma[j]),"fit_activation_rms":float(rms[j]),
                        "test_rows_with_changed_int8_codes":int(np.sum(np.any(codes(q_i)!=baseline_codes,axis=1)))}
            print(name,flush=True)
    test=candidate_report(qat,ranks,y["test"],range(len(q["test"])))
    test["metrics"][1]="Partial recall@500"
    assert test["by_arm"]["locked"]==p["held_out"]["by_arm"]["fit_repair_contribution"]
    out={"scope":"Diagnostic only. Reverse the sign of a previously locked scalar; compare eight nearest fit-coordinate RMS controls at the same absolute stored dose in both directions. Every arm is a physically materialized checkpoint. No control is selected using test outcomes.",
         "model":o.model,"locked_prune_report":o.prune_report.name,"tensor":tensor,
         "catalog_size":len(docs),"fit_control_queries":len(q["fit"]),"test_queries":len(q["test"]),
         "arms":arms,"held_out":test}
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--prune-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
