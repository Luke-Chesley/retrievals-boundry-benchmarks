"""Test conservative one-slot admission from a validation-selected scale scalar."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/"single_result_edit"))
from benchmark import encode
from esci_layernorm_select_served import candidate_report, project_judgments
from esci_matched_catalog import join_index
from semantic_relevance import sample
from token_two_sided_eligibility import esci_inputs
from wands_transfer import normalized_query
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def bounded_one(ordered,edited,docs,threshold):
    """Preserve the first 499 baseline IDs; compare rank 500 with 501–520."""
    result=ordered[:,:500].copy()
    if threshold is None:
        return result
    reserve=ordered[:,500:520]
    scores=np.einsum("nkd,nd->nk",docs[reserve],edited)
    best=np.argmax(scores,axis=1)
    i=np.arange(len(edited))
    displaced=np.einsum("nd,nd->n",docs[result[:,499]],edited)
    take=scores[i,best]-displaced>threshold
    result[take,499]=reserve[i,best][take]
    return result


def run(o):
    spec=importlib.util.spec_from_file_location("qat",LAB/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec); spec.loader.exec_module(qat)
    r=json.loads(o.recipe.read_text())
    s=r["requested_esci_split"]; name=r["model"]
    selected=json.loads(o.coalition.read_text())
    if selected["recipe"]!=o.recipe.name:
        raise ValueError("The validation selection does not refer to this recipe")
    edits=r["float_and_quant_fit"][selected["mode"]]["stored_edits"]
    mask=selected["validation_selected_mask"]
    chosen=[e for j,e in enumerate(edits) if mask&(1<<j)]
    if len(chosen)!=1:
        raise ValueError("Predeclare exactly one validation-selected edit")
    cfg=json.loads(Path("models.json").read_text())[name]
    opt=argparse.Namespace(cache=o.cache,model=name,threads=o.threads,esci_fit=s["fit"],esci_val=s["val"],
                           esci_test=s["test"],esci_offset=s["test_offset"])
    q,_,original,truth,group,pids=esci_inputs(opt,cfg,include_ids=True)
    if abs(o.fresh_offset-s["test_offset"])<s["test"]:
        raise ValueError("Fresh query offset overlaps original test")
    sampled,titles,_,pids_fresh=sample(o.cache,s["fit"],s["val"],s["test"],test_offset=o.fresh_offset,return_ids=True)
    fresh=sampled["test"]
    seen={normalized_query(t) for t in q}
    available=[i for i,t in enumerate(fresh["titles"]) if normalized_query(t) not in seen]
    hit=sorted(np.random.default_rng(546).choice(available,min(o.fresh_queries,len(available)),replace=False))
    all_ids,d,added=join_index(pids,original,pids_fresh,titles,
                              lambda xs:encode(o.cache,name,cfg,xs,False,48,o.threads,128,"esci-matched-union-vectors"))
    del original
    dest={pid:i for i,pid in enumerate(all_ids)}
    query={k:[q[i] for i in group[k]] for k in ("val","test")}
    query["fresh"]=[fresh["titles"][i] for i in hit]
    grades={k:[{dest[pids[j]]:y for j,y in truth[i].items()} for i in group[k]] for k in ("val","test")}
    fresh_grades=project_judgments(fresh,pids_fresh,all_ids)
    grades["fresh"]=[fresh_grades[i] for i in hit]
    levels=(1<<(r["bits"]-1))-1
    docs=qat.unit(qat.round_rows(d,levels))
    del d
    folder=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    g,_,vals=model_info(ckpt,allow_zero=True)
    parameters=dict(zip(layer_norm_parameters(g),[x.copy() for x in vals]))
    del g
    for item in chosen:
        parameters[item["tensor"]][item["coordinate"]]+=np.float32(item["stored_delta"])
    old={k:qat.score_ranks(forward_raw(ckpt,tok,cfg,v,o.threads),docs,levels,520) for k,v in query.items()}
    with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
        p=Path(tmp)/"edit.onnx"
        assert materialize(ckpt,p,*parameters.values())==1
        raw={k:forward_raw(p,tok,cfg,v,o.threads) for k,v in query.items()}
    edited={k:qat.unit(qat.round_rows(v,levels)) for k,v in raw.items()}
    candidates=(None,0.,.00025,.0005,.001,.002)
    valid=range(len(query["val"]))
    old_metrics=qat.measure(old["val"][:,:500],grades["val"],valid)
    trials=[]
    for t in candidates:
        rank=bounded_one(old["val"],edited["val"],docs,t)
        delta=(qat.measure(rank,grades["val"],valid)-old_metrics).mean(0)
        trials.append({"threshold":t,"validation_delta":delta.tolist(),
                       "admissions":int(np.count_nonzero(rank[:,499]!=old["val"][:,499]))})
    winner=max((arm for arm in trials if arm["validation_delta"][1]>=-.0025),
               key=lambda arm:(arm["validation_delta"][0],-arm["admissions"]))
    out={"scope":"One-slot policy: preserve baseline ranks 1–499; use the locked single-scale query edit to compare rank 500 with reserve ranks 501–520. Select minimum edited cosine margin on validation only. Both test cohorts use one shared coverage catalog; no test selection.",
         "recipe":o.recipe.name,"source_validation_coalition":o.coalition.name,"stored_edit":chosen[0],
         "catalog_size":len(docs),"fresh_only_documents":added,"validation_trials":trials,"chosen":winner,"test":{}}
    for part in ("test","fresh"):
        states={"identity":old[part][:,:500],"unconstrained_scalar":qat.score_ranks(raw[part],docs,levels,500)}
        states["selected_one_slot"]=bounded_one(old[part],edited[part],docs,winner["threshold"])
        states["zero_margin_diagnostic"]=bounded_one(old[part],edited[part],docs,0.)
        out["test"][part]={"query_count":len(query[part]),"metrics":candidate_report(qat,states,grades[part],range(len(query[part])))}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--coalition",type=Path,required=True)
    p.add_argument("--fresh-offset",type=int,default=5500)
    p.add_argument("--fresh-queries",type=int,default=96)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
