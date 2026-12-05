"""Ablate each learned MiniLM scalar, select a shorter support on validation, and verify it."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from token_two_sided_eligibility import esci_inputs
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def write_recipe(artifact,mode,active,source,destination):
    original=artifact["float_and_quant_fit"][mode]["stored_edits"]
    subset=[original[i] for i in active]
    result={k:artifact[k] for k in ("model","bits","requested_esci_split","metrics")}
    result.update({"source_recipe":source,"source_fit_mode":mode,"active_indices":active,
                   "float_and_quant_fit":{mode:{"stored_edits":subset}}})
    destination.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")


def run(o):
    artifact=json.loads(o.recipe.read_text())
    model=artifact["model"]
    split=artifact["requested_esci_split"]
    assert (split["fit"],split["val"],split["test"])==(512,96,256)
    levels=2**(artifact["bits"]-1)-1
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    cfg=json.loads(Path("models.json").read_text())[model]
    opts=argparse.Namespace(cache=o.cache,model=model,threads=o.threads,esci_offset=split["test_offset"])
    q,titles,d,truth,groups=esci_inputs(opts,cfg)
    valid,test=groups["val"],groups["test"]
    qd=qat.unit(qat.round_rows(d,levels))
    model_dir=o.cache/"models"/(model+"-"+cfg["revision"][:8])
    ckpt,tok=model_dir/"model.onnx",model_dir/"tokenizer.json"
    network,_,values=model_info(ckpt,allow_zero=True)
    weights=layer_norm_parameters(network)
    del network
    edits=artifact["float_and_quant_fit"][o.mode]["stored_edits"]
    if not edits:
        raise ValueError("The recipe selected no edit")
    v,h=forward_raw(ckpt,tok,cfg,[q[i] for i in valid],o.threads,return_normalized=True)
    np.testing.assert_allclose(v,h*values[0]+values[1],atol=2e-5,rtol=0)
    base=qat.score_ranks(v,qd,levels,500)
    def describe(rank, base, ids):
        values=[*qat.measure(rank,truth,ids).mean(0),qat.graded_retrieval(rank,truth,ids).mean()]
        swaps=sum(500-len(set(a)&set(b)) for a,b in zip(base,rank))
        return {"metrics":list(map(float,values)),"candidate_replacements":swaps}

    def fit_delta(active):
        d0=np.zeros_like(values[0])
        d1=np.zeros_like(values[1])
        for i in active:
            w=edits[i]
            d=(d0,d1)[weights.index(w["tensor"])]
            d[w["coordinate"]]+=np.float32(w["stored_delta"])
        return d0,d1

    def simulate(active):
        a,b=fit_delta(active)
        rank=qat.score_ranks(v+h*a+b,qd,levels,500)
        return describe(rank,base,valid)

    n=len(edits)
    complete=list(range(n))
    full=simulate(complete)
    before=describe(base,base,valid)
    loo=[]
    for i in complete:
        metrics=simulate([j for j in complete if j!=i])
        loo.append({"removed":i,"validation":metrics})
        if (i+1)%8==0:
            print(f"Ablated {i+1}/{n} individual learned scalars",flush=True)
    # These are model- and fit-specific intervention scores, not a semantic meaning for each weight.
    peel=sorted(loo,key=lambda t:(-t["validation"]["metrics"][0],-t["validation"]["metrics"][-1],
                                  -t["validation"]["metrics"][1],t["validation"]["candidate_replacements"],t["removed"]))
    path=[]
    removed=set()
    for drop in range(n+1):
        if drop:
            removed.add(peel[drop-1]["removed"])
        active=[j for j in complete if j not in removed]
        metrics=before if not active else full if drop==0 else simulate(active)
        path.append({"active_indices":active,"validation":metrics})
    # Require the full patch's validation Exact gain, plus the no-op floor on remaining graded metrics.
    eligible=[a for a in path if a["validation"]["metrics"][0]>=full["metrics"][0]-1e-12
              and all(a["validation"]["metrics"][j]>=before["metrics"][j]-.0025 for j in (1,2,4))]
    choice=min(eligible,key=lambda a:(len(a["active_indices"]),-a["validation"]["metrics"][-1])) if eligible else path[0]

    def verify(indices, active, baseline=None):
        texts=[q[i] for i in indices]
        before_raw=forward_raw(ckpt,tok,cfg,texts,o.threads)
        base=qat.score_ranks(before_raw,qd,levels,500) if baseline is None else baseline
        a,b=fit_delta(active)
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            dest=Path(tmp)/"fit.onnx"
            count=materialize(ckpt,dest,values[0]+a,values[1]+b)
            assert count==len(active)
            rank=qat.score_ranks(forward_raw(dest,tok,cfg,texts,o.threads),qd,levels,500)
        return describe(rank,base,indices)

    final=choice["active_indices"]
    actual=verify(valid,final,baseline=base)
    full_test=verify(test,complete)
    picked_test=verify(test,final) if final!=complete else full_test
    t=qat.score_ranks(forward_raw(ckpt,tok,cfg,[q[i] for i in test],o.threads),qd,levels,500)
    test0=describe(t,t,test)
    result={"recipe":o.recipe.name,"fit_mode":o.mode,
            "scope":"Leave one fitted float out at a time using the exact final-layer affine form on validation only. Order removals by Exact recall, graded nDCG@500, Substitute recall, then lower candidate churn. Check nested prefixes of that order, choose the smallest preserving full validation Exact and baseline graded metrics within 0.25 points. Physically re-encode the selected support; no claim this path finds the globally smallest subset.",
            "metric_names":[*artifact["metrics"],"Judged nDCG@500"],"validation_queries":len(valid),"heldout_queries":len(test),
            "original_coordinates":edits,"validation_baseline":before,"validation_full":full,
            "leave_one_out":loo,"removal_order":[p["removed"] for p in peel],"prune_path":path,
            "chosen":choice,"physical_validation":actual,
            "physical_validation_satisfies_pruning_rule":bool(actual["metrics"][0]>=full["metrics"][0]-1e-12 and
                all(actual["metrics"][j]>=before["metrics"][j]-.0025 for j in (1,2,4))),
            "test_baseline":test0,
            "test_full_patch":full_test,"test_pruned_patch":picked_test}
    if o.pruned_recipe_out:
        write_recipe(artifact,o.mode,final,o.recipe.name,o.pruned_recipe_out)
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps({"chosen_size":len(final),"validation_baseline":before,"full_validation":full,
                      "physical_validation":actual,"baseline":test0,"full":full_test,"pruned":picked_test}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--pruned-recipe-out",type=Path)
    run(p.parse_args())
