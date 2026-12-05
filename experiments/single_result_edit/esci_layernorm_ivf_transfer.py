"""Replay a fixed, trained LayerNorm patch behind independently rebuilt IVF indexes."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from approximate_index_replay import query_ivf
from token_two_sided_eligibility import esci_inputs
from wands_transfer import normalized_query
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def replay_heads(o,q,titles,truth,test,left,right):
    from verifier_cache import assets, run as rerank
    m,tk=assets(o.cache)
    chosen=sorted(np.random.default_rng(546).choice(len(test),min(o.rerank_queries,len(test)),replace=False))
    stats=Counter({k:0 for k in ("candidate_sets_changed","head_sets_changed","known_exact_in","known_exact_out",
                                 "known_irrelevant_in","known_irrelevant_out")})
    for row in chosen:
        a,b=left[row],right[row]
        if set(a)==set(b):
            continue
        query=test[row]
        ii=sorted(set(map(int,a))|set(map(int,b)))
        logits,_=rerank([(q[query],titles[j]) for j in ii],m,tk,o.threads,want_hidden=False)
        by_item=dict(zip(ii,map(float,logits)))
        p,z=(set(sorted(map(int,h),key=lambda j:-by_item[j])[:10]) for h in (a,b))
        stats["candidate_sets_changed"]+=1
        stats["head_sets_changed"]+=p!=z
        for key,g in (("known_exact",3),("known_irrelevant",0)):
            stats[key+"_in"]+=sum(truth[query].get(k)==g for k in z-p)
            stats[key+"_out"]+=sum(truth[query].get(k)==g for k in p-z)
        if stats["candidate_sets_changed"]%16==0:
            print(f"Reranked {stats['candidate_sets_changed']}/{len(chosen)} sampled lists",flush=True)
    return {"head_scope":"Fixed query sample; one shared frozen reranker score map per query and probe budget.",
            "queries":len(chosen),"sample_seed":546,"counts":dict(stats)}


def run(o):
    artifact=json.loads(o.recipe.read_text())
    split=artifact["requested_esci_split"]
    model=artifact["model"]
    cfg=json.loads(Path("models.json").read_text())[model]
    src=Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py"
    spec=importlib.util.spec_from_file_location("qat_experiment",src)
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    q,titles,d,truth,groups=esci_inputs(argparse.Namespace(cache=o.cache,model=model,threads=o.threads,esci_offset=o.offset),cfg)
    test=groups["test"]
    if o.offset!=split["test_offset"]:
        from semantic_relevance import sample
        old,_,_=sample(o.cache,split["fit"],split["val"],split["test"],test_offset=split["test_offset"])
        blocked={normalized_query(t) for part in old.values() for t in part["titles"]}
        test=[i for i in test if normalized_query(q[i]) not in blocked]
    texts=[q[i] for i in test]
    lev=2**(artifact["bits"]-1)-1
    d=qat.unit(qat.round_rows(d,lev))
    folder=o.cache/"models"/(model+"-"+cfg["revision"][:8])
    model_file,tk=folder/"model.onnx",folder/"tokenizer.json"
    v0=qat.unit(qat.round_rows(forward_raw(model_file,tk,cfg,texts,o.threads),lev))
    graph,_,orig=model_info(model_file,allow_zero=True)
    weights=dict(zip(layer_norm_parameters(graph),[a.copy() for a in orig]))
    del graph
    coords=artifact["float_and_quant_fit"][o.mode]["stored_edits"]
    for w in coords:
        weights[w["tensor"]][w["coordinate"]]+=np.float32(w["stored_delta"])
    with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
        file=Path(tmp)/"edited.onnx"
        assert materialize(model_file,file,*weights.values())==len(coords)
        v1=qat.unit(qat.round_rows(forward_raw(file,tk,cfg,texts,o.threads),lev))
    curves={}
    for seed in o.seeds:
        train=np.random.default_rng(seed).choice(len(d),min(8000,len(d)),replace=False)
        centers=qat.unit(MiniBatchKMeans(n_clusters=64,batch_size=768,max_iter=15,n_init=1,
                                         random_state=seed).fit(d[train]).cluster_centers_)
        groups=np.argmax(d@centers.T,axis=1)
        choices={}
        for probes in o.probes:
            b=[query_ivf(v,d,centers,groups,probes)[-1] for v in v0]
            e=[query_ivf(v,d,centers,groups,probes)[-1] for v in v1]
            if any(len(z)<10 for z in b+e):
                raise ValueError("The indexed corpus is too small for head metrics")
            m0=qat.measure(b,truth,test)
            m1=qat.measure(e,truth,test)
            grade0=qat.graded_retrieval(b,truth,test)
            grade1=qat.graded_retrieval(e,truth,test)
            delta=np.column_stack((m1-m0,grade1-grade0))
            boot=delta[np.random.default_rng(229).integers(0,len(test),size=(1000,len(test)))].mean(1)
            changes=[len(r)-len(set(r)&set(s)) for r,s in zip(b,e)]
            out={"test_deltas":delta.mean(0).tolist(),"paired_bootstrap_interval":np.quantile(boot,[.025,.975],axis=0).tolist(),
                 "candidate_sets_changed":sum(set(r)!=set(s) for r,s in zip(b,e)),
                 "baseline_slots_replaced":sum(changes)}
            if o.rerank_queries:
                out["fixed_reranker"]=replay_heads(o,q,titles,truth,test,b,e)
            choices[str(probes)]=out
        curves[str(seed)]=choices
        print(f"Replayed frozen index build {seed} for {len(test)} queries",flush=True)
    result={"scope":"Stored query-side patch and eight-bit serving vectors are fixed. For each seed freeze a 64-cell IVF index over documents and replay both encoders across the same searched-cell budgets. This measures offline retrieval, not live latency or final reranking.",
            "recipe":o.recipe.name,"training":o.mode,"offset":o.offset,"test_queries":len(test),"stored_weights":len(coords),
            "metric_names":[*artifact["metrics"],"Judged nDCG@500"],"curves":curves}
    if o.rerank_queries:
        result["scope"]=result["scope"].replace("This measures offline retrieval, not live latency or final reranking.","Also replays the fixed cross-encoder on a preselected test sample; no live latency was measured.")
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--offset",type=int,default=6750)
    p.add_argument("--seeds",type=int,nargs="+",default=[971,983,1009])
    p.add_argument("--probes",type=int,nargs="+",default=[8,16,32,64])
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--rerank-queries",type=int,default=0,help="A deterministic sample for paired final-head replay.")
    run(p.parse_args())
