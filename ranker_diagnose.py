"""Explain where candidate-set changes from direct E5 edits go in frozen MiniLM."""
import argparse
import json
from pathlib import Path

import numpy as np

from weight_edit import DATA, forward_raw, l2
from weight_lab import bundle, evaluate, top500


def audit(B, new_raw, old_raw):
    ix=B["test"]
    base,edited=[top500(l2(q)@B["doc"].T) for q in (old_raw,new_raw)]
    down=[np.take_along_axis(pool,np.argsort(-np.take_along_axis(B["side"][ix],pool,1),
                                              kind="stable",axis=1),1)[:,:10]
          for pool in (base,edited)]
    grades=B["labels"][ix]
    summary={k:0 for k in ("added","added_positive","added_positive_served","removed","removed_positive",
                           "removed_positive_previously_served","queries_changed_set","queries_changed_served",
                           "queries_with_positive_addition","queries_new_positive_served")}
    for i,(old,new) in enumerate(zip(base,edited)):
        add=np.setdiff1d(new,old,assume_unique=True)
        remove=np.setdiff1d(old,new,assume_unique=True)
        assert len(add)==len(remove)
        addp=add[grades[i,add]>0]
        remp=remove[grades[i,remove]>0]
        shown=np.intersect1d(addp,down[1][i],assume_unique=True)
        lost=np.intersect1d(remp,down[0][i],assume_unique=True)
        values=(len(add),len(addp),len(shown),len(remove),len(remp),len(lost),
                bool(len(add)),not np.array_equal(down[0][i],down[1][i]),bool(len(addp)),bool(len(shown)))
        for k,v in zip(summary,values):
            summary[k]+=int(v)
    metrics=[evaluate(raw,B,ix)[:,3] for raw in (old_raw,new_raw)]
    diff=metrics[1]-metrics[0]
    summary.update(queries=len(ix),ndcg_up=int((diff>1e-12).sum()),ndcg_down=int((diff<-1e-12).sum()),
                   ndcg_same=int((abs(diff)<=1e-12).sum()),ndcg_delta=float(diff.mean()))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/ranker_followup/visibility.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("checkpoints",nargs="*",type=Path,help="Extra E5 ONNX recipes to audit")
    a=p.parse_args()
    cfg=json.loads(Path("models.json").read_text())
    folder=a.cache/"models"/("e5-"+cfg["e5"]["revision"][:8])
    tok=folder/"tokenizer.json"
    orig=folder/"model.onnx"
    results={}
    supplied=[a.cache/"weight-edit-e5-selected.onnx",a.cache/
              json.loads(Path("results/weight_lab/distill/e5.json").read_text())["results"]
              ["distill_boundary_mix0.55_reg0.2_1.5"]["checkpoint_file"]]+a.checkpoints
    for ds in DATA:
        B=bundle(a.cache,"e5",cfg,ds,a.threads,fit_test=False)
        old=forward_raw(orig,tok,cfg["e5"],B["texts"],a.threads)
        results[ds]={path.name:audit(B,forward_raw(path,tok,cfg["e5"],B["texts"],a.threads),old)
                     for path in supplied}
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
