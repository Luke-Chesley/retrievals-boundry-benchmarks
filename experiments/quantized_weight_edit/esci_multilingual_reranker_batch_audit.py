"""Same candidate union, comparing batch versus independent pairs in quantized and float mMARCO."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from benchmark import download
from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG,MODEL,ENCODER_SHA,RANKER,RANKER_REV,assets,catalogue,check_asset,qat,
    forward_raw,layer_norm_parameters,materialize,model_info,
)
from experiments.quantized_weight_edit.esci_multilingual_scalar_case import grade_counts,head,targets

FLOAT_SHA="3e9a03ed1e966f7c5288dd4230e3d6a9bf5e3a170a06f1f4241c5bca12c6487c"


def outcome(states,ids,score,label,target):
    table=dict(zip(ids,map(float,score)))
    heads={k:head(v,table) for k,v in states.items()}
    return {k:{"grade_counts":grade_counts(r,label),"target_rerank":r.index(target)+1 if target in r else None}
            for k,r in heads.items()},heads


def score_modes(kind,ranker,tok,states,text,titles,truth,target,threads):
    from verifier_cache import prepare,run
    prepared=prepare(ranker,tok,threads,want_hidden=False)
    ids=sorted({int(j) for v in states.values() for j in v})
    pairs=[(text,titles[j]) for j in ids]
    full,_=run(pairs,ranker,tok,threads,want_hidden=False,prepared=prepared)
    alone,_=run(pairs,ranker,tok,threads,want_hidden=False,prepared=prepared,isolate_indices=range(len(pairs)))
    diff=np.abs(full.astype(float)-alone.astype(float))
    fa,h0=outcome(states,ids,full,truth,target)
    sa,h1=outcome(states,ids,alone,truth,target)
    print(kind,len(pairs),"max drift",float(diff.max()),flush=True)
    return {"same_pairs":len(ids),"max_abs_score_drift":float(diff.max()),
            "median_abs_score_drift":float(np.median(diff)),
            "p95_abs_score_drift":float(np.quantile(diff,.95)),
            "abs_score_drift_above_1e-3":int(np.count_nonzero(diff>1e-3)),
            "arms_with_head_members_changed":sorted(k for k in h0 if set(h0[k])!=set(h1[k])),
            "by_arm_batched":fa,"by_arm_isolated":sa}


def run(o):
    x=json.loads(o.locked.read_text())
    case=x["by_locale"]["es"]
    e=case["stored_edit"]
    target=case["target"]
    if x["revision"]!=CFG["revision"] or not e or not target:
        raise ValueError("Expected the fixed Spanish physical case")
    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=root/"model.onnx",root/"tokenizer.json"
    for f,sha in zip((ckpt,tok),ENCODER_SHA): check_asset(f,sha)
    m,p,(gamma,beta)=model_info(ckpt,allow_zero=True)
    tensor,_=layer_norm_parameters(m)
    del m,p
    q,docs,labels,_,titles=catalogue(o,"es")
    raw=forward_raw(ckpt,tok,CFG,q["fit"],o.threads)
    ranks=qat.score_ranks(raw,docs,127,560)
    pos,i,item=targets(ranks,labels["fit"])[target["fit_case_order"]-1]
    if i+1!=target["fit_query_ordinal"] or pos!=target["fit_batch_retrieval_rank"] or e["tensor"]!=tensor:
        raise ValueError("Locked case differs from the physical fit fixture")
    txt=q["fit"][i]
    row=forward_raw(ckpt,tok,CFG,[txt],o.threads)
    same=qat.score_ranks(row,docs,127,560)[0]
    if same.tolist().index(item)+1!=target["before_retrieval_rank"]:
        raise ValueError("Baseline isolated ranks differ")
    trials=case["screened_cases"][target["fit_case_order"]-1]["physical_checks"]
    recipes={"locked":(e["coordinate"],e["stored_delta"]),"sign_reverse":(e["coordinate"],-e["stored_delta"])}
    for t in trials:
        if t["coordinate"]!=e["coordinate"]:
            recipes[f"fitted_alternative_{t['coordinate']}"]=(t["coordinate"],t["stored_delta"])
    rr={"identity":same[:500]}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        f=Path(td)/"patched.onnx"
        for name,(j,delta) in recipes.items():
            g=gamma.copy()
            g[j]+=np.float32(delta)
            assert materialize(ckpt,f,g,beta)==1
            rr[name]=qat.score_ranks(forward_raw(f,tok,CFG,[txt],o.threads),docs,127,500)[0]
    if rr["locked"].tolist().index(item)+1!=target["after_retrieval_rank"]:
        raise ValueError("Physical target rank differs")
    quant,rank_tok=assets(o.cache)
    flt=quant.with_name("ranker-float.onnx")
    download(f"https://huggingface.co/{RANKER}/resolve/{RANKER_REV}/onnx/model.onnx",flt)
    check_asset(flt,FLOAT_SHA)
    result={"scope":"Same locked fitted target and candidate lists; scores never compared across numeric checkpoints. Score the same per-case candidate union in native length-sorted batches versus one pair at a time. Quantized and float official ONNX exports differ by graph, so this probes but does not prove the internal cause of every score difference.",
            "locked_scalar_case":o.locked.name,"reranker":RANKER,"revision":RANKER_REV,
            "float_sha256":FLOAT_SHA,"by_checkpoint":{}}
    for name,path in (("dynamic_int8",quant),("float32",flt)):
        result["by_checkpoint"][name]=score_modes(name,path,rank_tok,rr,txt,titles,labels["fit"][i],item,o.threads)
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--locked",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
