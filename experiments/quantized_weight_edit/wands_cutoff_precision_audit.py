"""Replay an unchanged WANDS cutoff patch with different index/query roundings."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize
from wands_cutoff_tail_policy import bound


def run(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    fit=json.loads(o.fit_report.read_text())
    cap=json.loads(o.cap_report.read_text())
    if (fit["model"],fit["model_revision"],fit["catalog_size"])!=(o.model,cfg["revision"],len(titles)):
        raise ValueError("Expected the exact WANDS fit catalogue")
    if cap["model"]!=o.model or cap["locked_fit_report"]!=o.fit_report.name:
        raise ValueError("Expected the exact WANDS cap calibration")
    _,vectors,_=qat.fit_catalog(o,cfg)
    edit=gamma.copy()
    edits=fit["methods"]["admit"]["stored_edits"]
    if not edits:
        raise ValueError("No nonidentity admission patch")
    for e in edits:
        if e["tensor"]!=tensor:
            raise ValueError("Unexpected initializer")
        edit[e["coordinate"]]+=np.float32(e["stored_delta"])
    baseline=forward_raw(ckpt,tok,cfg,q["test"],o.threads)
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"edited.onnx"
        assert materialize(ckpt,fn,edit,beta)==len(edits)
        changed=forward_raw(fn,tok,cfg,q["test"],o.threads)
    out={"scope":"Pure holdout sensitivity, no refitting or cap re-selection. Compare the already selected physical WANDS patch and cap under each precision's own baseline. Round title and query vectors symmetrically per row; float is normalized without rounding.",
         "model":o.model,"stored_weights":len(edits),"cap":cap["chosen"]["budget"],"locked_fit_report":o.fit_report.name,"precisions":{}}
    for bits in (6,8,10,None):
        if bits:
            levels=(1<<(bits-1))-1
            index=qat.unit(qat.round_rows(vectors,levels))
            if bits==8:
                assert np.array_equal(docs,index)
            before=qat.score_ranks(baseline,index,levels,2000)
            after=qat.score_ranks(changed,index,levels,2000)
        else:
            index=qat.unit(vectors)
            before=qat.stable_topk(qat.unit(baseline)@index.T,2000)
            after=qat.stable_topk(qat.unit(changed)@index.T,2000)
        arms={"identity":before[:,:500],"unbounded":after[:,:500],
              "bounded":np.asarray([bound(a,b,cap["chosen"]["budget"]) for a,b in zip(before,after)])}
        result=candidate_report(qat,arms,y["test"],range(len(q["test"])))
        result["metrics"][1]="Partial recall@500"
        if bits==8:
            assert result==cap["held_out"]
        out["precisions"][str(bits) if bits else "float"]=result
        print(bits,[(k,v["delta"][0]) for k,v in result["by_arm"].items()],flush=True)
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--fit-report",type=Path,required=True)
    p.add_argument("--cap-report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
