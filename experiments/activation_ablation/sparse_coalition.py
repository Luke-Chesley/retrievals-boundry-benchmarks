"""Enumerate all subsets of a locked handful of physical LayerNorm updates."""
import argparse
import importlib.util
import json
from math import factorial
from pathlib import Path
import sys
import tempfile

import numpy as np

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/"single_result_edit"))
from token_two_sided_eligibility import esci_inputs
from weight_edit import forward_raw,layer_norm_parameters,materialize,model_info


def contributions(values,n):
    """Average a coordinate's marginal score change over all addition orders."""
    result=np.zeros((n,*values[0].shape))
    for i in range(n):
        for subset in range(1<<n):
            if subset&(1<<i):
                continue
            size=subset.bit_count()
            weight=factorial(size)*factorial(n-size-1)/factorial(n)
            result[i]+=weight*(values[subset|(1<<i)]-values[subset])
    return result


def run(o):
    spec=importlib.util.spec_from_file_location("qat",LAB/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec); spec.loader.exec_module(qat)
    recipe=json.loads(o.recipe.read_text())
    split,name=recipe["requested_esci_split"],recipe["model"]
    cfg=json.loads(Path("models.json").read_text())[name]
    args=argparse.Namespace(cache=o.cache,model=name,threads=o.threads,esci_fit=split["fit"],esci_val=split["val"],
                            esci_test=split["test"],esci_offset=split["test_offset"])
    q,_,d,truth,groups=esci_inputs(args,cfg)
    idx=np.r_[groups["val"],groups["test"]]; nval=len(groups["val"])
    texts=[q[i] for i in idx]
    lev=(1<<(recipe["bits"]-1))-1
    docs=qat.unit(qat.round_rows(d,lev))
    del d
    folder=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    model,_,tensors=model_info(ckpt,allow_zero=True)
    parameters=dict(zip(layer_norm_parameters(model),tensors))
    del model
    wname,bname=tuple(parameters)
    raw,h=forward_raw(ckpt,tok,cfg,texts,o.threads,return_normalized=True)
    np.testing.assert_allclose(raw,h*parameters[wname]+parameters[bname],atol=2e-5,rtol=0.)
    edits=recipe["float_and_quant_fit"][o.mode]["stored_edits"]
    if not 1<=len(edits)<=6:
        raise ValueError("Coalition replay is intended for at most six edited scalars")
    def score(vector):
        rank=qat.score_ranks(vector,docs,lev,500)
        return rank,np.column_stack((qat.measure(rank,truth,idx),qat.graded_retrieval(rank,truth,idx)))
    full=(1<<len(edits))-1
    orig,r0=score(raw)
    if o.event_census:
        baseline_reserve=qat.score_ranks(raw,docs,lev,2000)[nval:]
    metrics={0:r0}; rank_cache={0:orig}
    for mask in range(1,full+1):
        pick=[e for j,e in enumerate(edits) if mask&(1<<j)]
        altered=raw.copy()
        for e in pick:
            pos=e["coordinate"]; delta=np.float32(e["stored_delta"])
            altered[:,pos]+=delta*h[:,pos] if e["tensor"]==wname else delta
        rank_cache[mask],metrics[mask]=score(altered)
    validation=lambda mask:(metrics[mask][:nval]-r0[:nval]).mean(0)
    okay=[mask for mask in metrics if validation(mask)[1]>=-.0025 and validation(mask)[2]>=-.0025]
    winner=max(okay,key=lambda m:(validation(m)[0],-m.bit_count(),-m))
    out={"scope":"All subsets of a locked fit. Select using validation only; test scores are diagnostic. Check the selected subset and full edit as physical ONNX checkpoints.",
         "recipe":o.recipe.name,"mode":o.mode,"validation_queries":nval,"test_queries":len(idx)-nval,
         "metrics":recipe["metrics"]+["judged nDCG@500"],"stored_full_edit":edits,"validation_selected_mask":winner,
         "subset_mask_order":"Bit i is the i-th listed stored coordinate. Mask 0 is the pretrained model.",
         "subsets":{m:{"validation_delta":validation(m).tolist(),
                        "test_predicted_delta":(a[nval:]-r0[nval:]).mean(0).tolist()} for m,a in metrics.items()},
         "mean_order_averaged_coordinate_effect_on_test":contributions(metrics,len(edits))[:,nval:].mean(1).tolist(),
         "physical":{}}
    physical_masks={winner,full}
    if o.physical_singletons:
        physical_masks.update(1<<i for i in range(len(edits)))
        out["scope"]+=" Also physically replay every singleton as a diagnostic, not a selection step."
    for mask in sorted(physical_masks):
        dst={k:v.copy() for k,v in parameters.items()}
        for j,e in enumerate(edits):
            if mask&(1<<j):
                dst[e["tensor"]][e["coordinate"]]+=np.float32(e["stored_delta"])
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            p=Path(tmp)/"edited.onnx" if mask else ckpt
            if mask:
                assert materialize(ckpt,p,*dst.values())==mask.bit_count()
            actual=forward_raw(p,tok,cfg,texts,o.threads)
        ranks,val=score(actual)
        diff=val[nval:]-r0[nval:]
        bs=np.random.default_rng(229).integers(len(diff),size=(1000,len(diff)))
        out["physical"][mask]={"test_delta":diff.mean(0).tolist(),
                              "test_paired_interval":np.quantile(diff[bs].mean(1),[.025,.975],axis=0).tolist(),
                              "matching_simulated_top500_sets":sum(set(a)==set(b) for a,b in zip(ranks,rank_cache[mask])),
                              "test_candidate_replacements":sum(500-len(set(a)&set(b)) for a,b in zip(ranks[nval:],orig[nval:]))}
        if o.event_census:
            buckets={"501–520":0,"521–600":0,"601–2000":0,"below top 2000":0}
            loss=changes=0
            for ii,a,b,ref in zip(idx[nval:],orig[nval:],ranks[nval:],baseline_reserve):
                a,b=set(a),set(b)
                gained=[j for j in b-a if truth[ii].get(j)==3]
                lost=[j for j in a-b if truth[ii].get(j)==3]
                changes+=bool(gained or lost)
                loss+=len(lost)
                pos={j:k for k,j in enumerate(ref,1)}
                for j in gained:
                    k=pos.get(j,2001)
                    tag="501–520" if k<=520 else "521–600" if k<=600 else "601–2000" if k<=2000 else "below top 2000"
                    buckets[tag]+=1
            out["physical"][mask]["known_exact_candidate_events"]={"admission_by_original_rank":buckets,
                                                                    "evicted":loss,"queries_with_any":changes}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(out["validation_selected_mask"],out["physical"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--physical-singletons",action="store_true",help="Check each singleton arm with a physically edited ONNX graph.")
    p.add_argument("--event-census",action="store_true",help="Count physical Exact admissions and evictions by original rank band.")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
