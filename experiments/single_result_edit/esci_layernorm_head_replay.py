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


def run(o):
    recipe=json.loads(o.recipe.read_text())
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    name=recipe["model"]
    cfg=json.loads(Path("models.json").read_text())[name]
    split=recipe["requested_esci_split"]
    assert (split["fit"],split["val"],split["test"])==(512,96,256)
    q,title,d,truth,groups=esci_inputs(argparse.Namespace(cache=o.cache,model=name,threads=o.threads,
                                                        esci_offset=split["test_offset"]),cfg)
    model_dir=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=model_dir/"model.onnx",model_dir/"tokenizer.json"
    levels=2**(recipe["bits"]-1)-1
    quant_docs=qat.unit(qat.round_rows(d,levels))
    indices=sorted(np.random.default_rng(546).choice(groups["test"],min(o.queries,len(groups["test"])),replace=False))
    queries=[q[i] for i in indices]
    base=qat.score_ranks(forward_raw(ckpt,tok,cfg,queries,o.threads),quant_docs,levels,500)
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
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--queries",type=int,default=96)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
