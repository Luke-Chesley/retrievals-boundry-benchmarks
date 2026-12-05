"""Compare original and new queries with a single judgment-covered ESCI item index."""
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
from semantic_relevance import sample
from token_two_sided_eligibility import esci_inputs
from wands_transfer import normalized_query
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def join_index(old_ids, old_docs, fresh_ids, fresh_titles, encode_missing):
    """Reuse physical original vectors; encode new product IDs only."""
    ids=sorted(set(old_ids)|set(fresh_ids))
    mapping={key:n for n,key in enumerate(ids)}
    found=set(old_ids)
    new=sorted(((mapping[k],t) for k,t in zip(fresh_ids,fresh_titles) if k not in found),
               key=lambda jt:(len(jt[1]),jt[0]))
    index=np.empty((len(ids),old_docs.shape[-1]),dtype=old_docs.dtype)
    index[[mapping[k] for k in old_ids]]=old_docs
    for at in range(0,len(new),1536):
        part=new[at:at+1536]
        index[[j for j,_ in part]]=encode_missing([t for _,t in part])
    return ids,index,len(new)


def run(o):
    spec=importlib.util.spec_from_file_location("qat",LAB/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec); spec.loader.exec_module(qat)
    r=json.loads(o.recipe.read_text())
    name,split=r["model"],r["requested_esci_split"]
    cfg=json.loads(Path("models.json").read_text())[name]
    args=argparse.Namespace(cache=o.cache,model=name,threads=o.threads,esci_fit=split["fit"],esci_val=split["val"],
                            esci_test=split["test"],esci_offset=split["test_offset"])
    old,_,d,old_truth,parts,old_ids=esci_inputs(args,cfg,include_ids=True)
    if abs(o.fresh_offset-split["test_offset"])<split["test"]:
        raise ValueError("Use a disjoint test offset")
    sampled,fresh_titles,_,fresh_ids=sample(o.cache,split["fit"],split["val"],split["test"],
                                                 test_offset=o.fresh_offset,return_ids=True)
    fresh=sampled["test"]
    seen={normalized_query(q) for q in old}
    eligible=[i for i,q in enumerate(fresh["titles"]) if normalized_query(q) not in seen]
    picked=sorted(np.random.default_rng(546).choice(eligible,min(len(eligible),o.fresh_queries),replace=False))
    ids,d_union,added=join_index(old_ids,d,fresh_ids,fresh_titles,
            lambda titles:encode(o.cache,name,cfg,titles,False,48,o.threads,128,"esci-matched-union-vectors"))
    del d
    index={pid:j for j,pid in enumerate(ids)}
    indices={"original":list(parts["test"]), "fresh":picked}
    queries={"original":[old[i] for i in indices["original"]],
             "fresh":[fresh["titles"][i] for i in picked]}
    fresh_labels=project_judgments(fresh,fresh_ids,ids)
    labels={"original":[{index[old_ids[k]]:v for k,v in old_truth[i].items()} for i in indices["original"]],
            "fresh":[fresh_labels[j] for j in picked]}
    levels=(1<<(r["bits"]-1))-1
    docs=qat.unit(qat.round_rows(d_union,levels))
    del d_union
    folder=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    graph,_,v=model_info(ckpt,allow_zero=True)
    baseline=dict(zip(layer_norm_parameters(graph),v))
    del graph
    stored=r["float_and_quant_fit"][o.mode]["stored_edits"]
    if any(m<=0 or m>=(1<<len(stored)) for m in o.masks):
        raise ValueError("A nonzero stored-coordinate mask is required per arm")
    masks=[0,*dict.fromkeys(o.masks)]
    original_names={m:("identity" if m==0 else "mask-"+str(m)) for m in masks}
    states={part:{} for part in queries}
    arms={}
    for mask in masks:
        coords=[e for j,e in enumerate(stored) if mask&(1<<j)]
        label=original_names[mask]
        if coords:
            target={k:x.copy() for k,x in baseline.items()}
            for e in coords:
                target[e["tensor"]][e["coordinate"]]+=np.float32(e["stored_delta"])
            with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
                path=Path(tmp)/"patched.onnx"
                assert materialize(ckpt,path,*target.values())==len(coords)
                vectors={part:forward_raw(path,tok,cfg,texts,o.threads) for part,texts in queries.items()}
        else:
            vectors={part:forward_raw(ckpt,tok,cfg,texts,o.threads) for part,texts in queries.items()}
        # One shared physical index; use the same query batches across both arm types.
        for part,vectors_i in vectors.items():
            states[part][label]=qat.score_ranks(vectors_i,docs,levels,500)
        arms[label]={"stored_edits":coords}
        print(label,flush=True)
    out={"scope":"Build exactly one index for original and fresh query cohorts from the original public product IDs plus all missing products from the fresh sample's index. Original vectors are reused; only fresh-only titles are encoded. No refitting or selection. The union uses judged product identities for coverage, not labels for scoring, and is an offline diagnostic.",
         "recipe":o.recipe.name,"mode":o.mode,"original_catalog_size":len(old_ids),"fresh_only_products":added,"shared_catalog_size":len(ids),
         "fresh_query_offset":o.fresh_offset,"fresh_sample_seed":546,"original_test_offset":split["test_offset"],
         "arms":arms,"query_cohorts":{}}
    for cohort,truth in labels.items():
        count=len(truth)
        out["query_cohorts"][cohort]={"queries":count,"known_exact_in_index":sum(sum(y==3 for y in row.values()) for row in truth),
           "queries_with_any_known_exact_in_index":sum(3 in row.values() for row in truth),
           "candidate_metrics":candidate_report(qat,states[cohort],truth,range(count))}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--masks",nargs="+",type=int,required=True)
    p.add_argument("--fresh-offset",type=int,default=5500)
    p.add_argument("--fresh-queries",type=int,default=96)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
