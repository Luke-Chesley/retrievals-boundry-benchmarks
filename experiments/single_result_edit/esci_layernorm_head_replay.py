"""Replay a learned sparse LayerNorm checkpoint through the final cross-encoder."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def bounded_admit(base,edited,slots,k=500):
    original=list(map(int,base[:k]))
    already=set(original)
    reserve=set(map(int,base[k:]))
    picks=[int(j) for j in edited if j not in already and j in reserve][:slots]
    return original[:-len(picks)]+picks if picks else original


def graded_ndcg500(indices, order, truth):
    discount=1/np.log2(np.arange(2,502))
    result=[]
    gain={3:3.,2:1.}
    for i,row in zip(indices,order):
        given=truth[i]
        ideal=sorted((gain.get(v,0.) for v in given.values()),reverse=True)[:500]
        ideal_dcg=float(np.asarray(ideal)@discount[:len(ideal)])
        retrieved=np.asarray([gain.get(given.get(int(j)),0.) for j in row[:500]])
        result.append(float(retrieved@discount[:len(retrieved)])/max(ideal_dcg,1.))
    return np.asarray(result)


def run(o):
    recipe=json.loads(o.recipe.read_text())
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    name=recipe["model"]
    cfg=json.loads(Path("models.json").read_text())[name]
    split=recipe["requested_esci_split"]
    offset=split["test_offset"] if o.test_offset is None else o.test_offset
    catalog_fit=getattr(o,"catalog_fit",None) or split["fit"]
    catalog_val=getattr(o,"catalog_validation",None) or split["val"]
    q,title,d,truth,groups=esci_inputs(argparse.Namespace(cache=o.cache,model=name,threads=o.threads,esci_offset=offset,
                                                        esci_fit=catalog_fit,esci_val=catalog_val,esci_test=split["test"]),cfg)
    test=groups["test"]
    if offset!=split["test_offset"]:
        from semantic_relevance import sample
        from wands_transfer import normalized_query
        old,_,_=sample(o.cache,split["fit"],split["val"],split["test"],test_offset=split["test_offset"])
        old_queries={normalized_query(t) for part in old.values() for t in part["titles"]}
        test=[i for i in test if normalized_query(q[i]) not in old_queries]
    model_dir=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=model_dir/"model.onnx",model_dir/"tokenizer.json"
    bits=recipe["bits"] if o.index_bits is None else o.index_bits
    levels=2**(bits-1)-1 if bits else None
    quant_docs=qat.unit(qat.round_rows(d,levels))
    indices=sorted(np.random.default_rng(546).choice(test,min(o.queries,len(test)),replace=False))
    queries=[q[i] for i in indices]
    before_raw=forward_raw(ckpt,tok,cfg,queries,o.threads)
    reserve=qat.score_ranks(before_raw,quant_docs,levels,2000 if o.tail_slots else 500)
    base=reserve[:,:500]
    network,_,original=model_info(ckpt,allow_zero=True)
    targets=dict(zip(layer_norm_parameters(network),[v.copy() for v in original]))
    del network
    edits=recipe["float_and_quant_fit"][o.mode]["stored_edits"]
    for e in edits:
        target=targets[e["tensor"]]
        target[e["coordinate"]]+=np.float32(e["stored_delta"])
    with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
        path=Path(tmp)/"edited.onnx"
        count=materialize(ckpt,path,*targets.values())
        assert count==len(edits)
        patched=qat.score_ranks(forward_raw(path,tok,cfg,queries,o.threads),quant_docs,levels,500)
    if o.tail_slots:
        patched=np.asarray([bounded_admit(before,after,o.tail_slots) for before,after in zip(reserve,patched)])
    if o.rerank_judged_exact_only:
        slots=[k for k,i in enumerate(indices)
               if any(truth[i].get(j)==3 for j in set(patched[k])-set(base[k]))]
        indices=[indices[k] for k in slots]
        base=base[slots]
        patched=patched[slots]
    candidate_metrics={}
    if len(indices) and (o.skip_rerank or offset!=split["test_offset"] or o.tail_slots):
        m0=qat.measure(base,truth,indices)
        m1=qat.measure(patched,truth,indices)
        diff=m1-m0
        rng=np.random.default_rng(229)
        sample=diff[rng.integers(len(diff),size=(1000,len(diff)))].mean(1)
        candidate_metrics={"test_offset":offset,"test_queries":len(indices),"catalog_titles":len(d),
                           "baseline_metrics":m0.mean(0).tolist(),"test_deltas":diff.mean(0).tolist(),
                           "paired_bootstrap_interval":np.quantile(sample,[.025,.975],axis=0).tolist(),
                           "metric_names":recipe["metrics"]}
    if o.include_graded500 and len(indices):
        a,b=graded_ndcg500(indices,base,truth),graded_ndcg500(indices,patched,truth)
        diff=b-a
        rng=np.random.default_rng(229)
        boot=diff[rng.integers(0,len(diff),size=(1000,len(diff)))].mean(1)
        candidate_metrics["judged_ndcg_at_500"]={"before":float(a.mean()),"after":float(b.mean()),
            "point_delta":float(diff.mean()),"paired_query_bootstrap":np.quantile(boot,[.025,.975]).tolist(),
            "gains":{"Exact":3,"Substitute":1,"other_or_unjudged":0}}
    if not o.skip_rerank:
        scorer,tokenpath=assets(o.cache)
    totals=Counter({k:0 for k in ("test_queries","candidate_lists_changed","candidate_replacements","head_lists_changed",
                                  "known_exact_entered","known_exact_left","known_irrelevant_entered","known_irrelevant_left")})
    for j,i in enumerate(indices):
        totals["test_queries"]+=1
        a,b=list(map(int,base[j])),list(map(int,patched[j]))
        if set(a)==set(b):
            continue
        totals["candidate_lists_changed"]+=1
        totals["candidate_replacements"]+=500-len(set(a)&set(b))
        if o.skip_rerank:
            continue
        ids=sorted(set(a)|set(b))
        scores,_=rerank([(q[i],title[k]) for k in ids],scorer,tokenpath,o.threads,want_hidden=False)
        lookup=dict(zip(ids,map(float,scores)))
        x,y=(set(sorted(arr,key=lambda k:-lookup[k])[:10]) for arr in (a,b))
        gained,lost=y-x,x-y
        totals["head_lists_changed"]+=bool(gained)
        for tag,grade in (("known_exact",3),("known_irrelevant",0)):
            totals[tag+"_entered"]+=sum(truth[i].get(k)==grade for k in gained)
            totals[tag+"_left"]+=sum(truth[i].get(k)==grade for k in lost)
        if totals["candidate_lists_changed"]%16==0:
            print(f"{totals['candidate_lists_changed']}/{len(indices)} changed lists replayed",flush=True)
    result={"recipe":o.recipe.name,"fit_mode":o.mode,"stored_weights_changed":count,"sample_seed":546,
            "scope":"Re-materialized stored ONNX edits on the frozen query encoder. Row-rounded query and item vectors match the sparse training experiment. Score the union of baseline and treatment candidates once per held-out query using frozen MiniLM.", "counts":dict(totals)}
    if o.rerank_judged_exact_only:
        result["sample_definition"]="All selected holdout queries where the locked policy admitted a judged Exact. Conditional diagnostic, not a population-wide estimate."
    if (catalog_fit,catalog_val)!=(split["fit"],split["val"]):
        result["catalog_override"]={"fit_queries":catalog_fit,"validation_queries":catalog_val,
                                    "scope":"Only the sampled item catalog changes; learned query weights are locked."}
    if o.index_bits is not None:
        result["index_bits"]=bits
    if o.tail_slots:
        result["tail_slot_limit"]=o.tail_slots
        result["admission_rule"]="Select from the edited top 500 only if the item was originally at ranks 501–2,000. Preserve all baseline candidates except the locked number of tail replacements."
    if candidate_metrics:
        result["candidate_metrics"]=candidate_metrics
    if o.skip_rerank:
        result["scope"]="Locked physically materialized LayerNorm edits, evaluated in retrieval only; the reranker was not run."
        result["counts"]={k:totals[k] for k in ("test_queries","candidate_lists_changed","candidate_replacements")}
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--queries",type=int,default=96)
    p.add_argument("--test-offset",type=int)
    p.add_argument("--catalog-fit",type=int,help="Rebuild the sampled index with this many fit queries, using unchanged weights.")
    p.add_argument("--catalog-validation",type=int)
    p.add_argument("--skip-rerank",action="store_true")
    p.add_argument("--include-graded500",action="store_true",help="Also compute judged nDCG at the actual retrieval handoff depth.")
    p.add_argument("--tail-slots",type=int,choices=range(1,9),help="Use the edited model only to propose this many baseline tail swaps.")
    p.add_argument("--rerank-judged-exact-only",action="store_true",help="Diagnostic: replay only lists newly admitting a known Exact.")
    p.add_argument("--index-bits",type=int,choices=(0,6,8,10),help="Counterfactual serving precision; 0 uses unrounded vectors.")
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
