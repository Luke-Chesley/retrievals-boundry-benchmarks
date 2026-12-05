"""Run a locked four-arm scalar test on disjoint Spanish queries with fixed-index judgments."""
import argparse
import json
from pathlib import Path

from semantic_relevance import sample
from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG, ENCODER_SHA, MODEL, catalogue, check_asset, forward_raw, layer_norm_parameters, model_info, qat,
)
from experiments.quantized_weight_edit.esci_multilingual_scalar_reindex import (
    cached_patch, evaluate_towers, reindex,
)


def project(fresh, ids, frozen_ids, min_judged=2):
    """Keep a fixed-index Exact coverage floor; never use scores or treatment outcomes."""
    frozen={pid:i for i,pid in enumerate(frozen_ids)}
    chosen=[]; truth=[]; extra=[]
    for i,(row,labels) in enumerate(zip(fresh["idx"],fresh["labels"])):
        judged={ids[int(j)]:int(g) for j,g in zip(row,labels) if g>=0}
        on_index={frozen[pid]:g for pid,g in judged.items() if pid in frozen}
        exact_on=sum(g==3 for g in on_index.values())
        if len(on_index)<min_judged or not exact_on:
            continue
        chosen.append(i); truth.append(on_index)
        extra.append((len(judged),len(on_index),sum(g==3 for g in judged.values()),exact_on))
    return chosen,truth,extra


def run(o):
    from fit_boundary_margin_lp import candidate_report
    cfg_path=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    enc,tok=cfg_path/"model.onnx",cfg_path/"tokenizer.json"
    for f,sha in zip((enc,tok),ENCODER_SHA): check_asset(f,sha)
    original=json.loads(o.locked.read_text())
    if original["revision"]!=CFG["revision"]:
        raise ValueError("Locked model revision differs")
    edit=original["by_locale"]["es"]["stored_edit"]
    frozen,original_titles,_,frozen_ids=sample(o.cache,288,96,192,return_ids=True,locale="es")
    queries,d0,_,_,titles=catalogue(o,"es")
    if titles!=original_titles or queries["test"]!=frozen["test"]["titles"]:
        raise ValueError("Frozen index identity or official cohort mismatch")
    data,_,_,fresh_ids=sample(o.cache,0,0,o.count,test_offset=o.offset,return_ids=True,locale="es")
    fresh=data["test"]
    left=set().union(*(p["qkeys"] for p in frozen.values()))
    if left.intersection(fresh["qkeys"]):
        raise ValueError("Fresh window overlaps a previously used query")
    ix,truth,coverage=project(fresh,fresh_ids,frozen_ids)
    if not ix:
        raise ValueError("No fresh query has two in-index labels including an Exact")
    print(f"Fixed-index judgment coverage: {len(ix)}/{len(fresh['titles'])} queries eligible",flush=True)
    texts=[fresh["titles"][i] for i in ix]
    m,p,(gamma,beta)=model_info(enc,allow_zero=True)
    tensor,_=layer_norm_parameters(m)
    del m,p
    key,patch,token=cached_patch(o.cache,enc,tok,gamma,beta,tensor,edit)
    d1=reindex(o,titles,key)
    q0=forward_raw(enc,tok,CFG,texts,o.threads)
    q1=forward_raw(patch,token,CFG,texts,o.threads)
    ranks=evaluate_towers(q0,q1,d0,d1)
    result={"scope":"Fresh official Spanish query window disjoint from locked fit/validation/test, original frozen product index. Apply identical four locked physical arms. Eligibility requires at least two projected known judgments and one in-index known Exact; this is conditional on index coverage, not the full test population.",
            "locked_case":o.locked.name,"offset":o.offset,"window_size":o.count,"canonical_rows_available":len(fresh["titles"]),
            "eligible_queries":len(ix),"title_rows":len(titles),"stored_edit":edit,
            "coverage_fields":["judged_total","judged_inside_index","exact_total","exact_inside_index"],
            "eligible_judgment_counts":[sum(row[j] for row in coverage) for j in range(4)],
            "test_candidate_metrics":candidate_report(qat,ranks,truth,range(len(ix)))}
    temp=o.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--count",type=int,default=384)
    p.add_argument("--offset",type=int,default=192)
    p.add_argument("--locked",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    o=p.parse_args()
    if o.offset<192 or o.count<1: p.error("Choose a positive window disjoint from the official 192-query lock")
    run(o)
