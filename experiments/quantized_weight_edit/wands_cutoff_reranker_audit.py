"""Compare locked WANDS candidate edits under two cross-encoders, without refitting."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize, replay_fresh_heads
from esci_downstream_selected_ann import BGE_RERANKER_ID, BGE_RERANKER_REV, reranker_assets
from ranker_expansion import CE_ID, CE_REV
from wands_cutoff_tail_policy import bound
from wands_transfer import normalized_query


def locked_sample(texts,n):
    order=sorted(range(len(texts)),key=lambda i:hashlib.sha256(
        ("wands-cutoff-reranker-audit-v1:"+normalized_query(texts[i])).encode()).digest())
    if n<1 or n>len(order):
        raise ValueError("Invalid fixed query budget")
    return sorted(order[:n])


def run(o):
    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    fit=json.loads(o.fit_report.read_text())
    cap=json.loads(o.cap_report.read_text())
    if (fit["model"],fit["model_revision"],fit["catalog_size"])!=(o.model,cfg["revision"],len(titles)):
        raise ValueError("Expected the exact WANDS fit catalogue")
    if cap["model"]!=o.model or cap["locked_fit_report"]!=o.fit_report.name:
        raise ValueError("Expected the exact cap calibration")
    edits=fit["methods"]["admit"]["stored_edits"]
    if not edits:
        raise ValueError("No locked physical edit")
    target=gamma.copy()
    for x in edits:
        if x["tensor"]!=tensor:
            raise ValueError("Unexpected edited tensor")
        target[x["coordinate"]]+=np.float32(x["stored_delta"])
    # Recreate the full original batches before selecting any rows.
    old=qat.score_ranks(forward_raw(ckpt,tok,cfg,q["test"],o.threads),docs,127,2000)
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        path=Path(td)/"patch.onnx"
        assert materialize(ckpt,path,target,beta)==len(edits)
        new=qat.score_ranks(forward_raw(path,tok,cfg,q["test"],o.threads),docs,127,2000)
    fixed={"identity":old[:,:500],"unbounded":new[:,:500],
           "bounded":np.asarray([bound(a,b,cap["chosen"]["budget"]) for a,b in zip(old,new)])}
    result=candidate_report(qat,fixed,y["test"],range(len(q["test"])))
    result["metrics"][1]="Partial recall@500"
    if result!=cap["held_out"]:
        raise ValueError("Candidate replay disagrees with locked benchmark")
    picks=locked_sample(q["test"],o.queries)
    states={k:r[picks] for k,r in fixed.items()}
    texts=[q["test"][i] for i in picks]
    grades=[y["test"][i] for i in picks]
    candidate=candidate_report(qat,states,grades,range(len(texts)))
    candidate["metrics"][1]="Partial recall@500"
    out={"scope":"Fixed held-out hash sample chosen without rank or label outcomes. Reuse identical physical retrieval lists, label map and candidate budget under both frozen rerankers. Each reranker scores the same per-query candidate union; no score comparison across models or tuning from this study.",
         "retriever":o.model,"catalog_size":len(titles),"cohort_size":len(picks),
         "locked_fit_report":o.fit_report.name,"locked_cap_report":o.cap_report.name,
         "candidate_metrics":candidate,"rerankers":{}}
    for kind,rev in (("minilm",(CE_ID,CE_REV)),("bge",(BGE_RERANKER_ID,BGE_RERANKER_REV))):
        paths=reranker_assets(o.cache,kind)
        prog=o.progress.with_name(o.progress.stem+"-"+kind+o.progress.suffix) if o.progress else None
        out["rerankers"][kind]={"model":rev[0],"revision":rev[1],
                              **replay_fresh_heads(o.cache,o.threads,states,texts,titles,grades,prog,
                                                   "wands_"+kind,True,paths)}
    out_tmp=o.out.with_suffix(".tmp")
    out_tmp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    out_tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("bge","e5"),required=True)
    p.add_argument("--fit-report",type=Path,required=True)
    p.add_argument("--cap-report",type=Path,required=True)
    p.add_argument("--queries",type=int,default=96)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--progress",type=Path)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
