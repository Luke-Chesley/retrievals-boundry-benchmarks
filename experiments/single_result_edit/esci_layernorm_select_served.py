"""Choose an already fitted sparse patch by validation cross-encoder head quality."""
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
    qpath=Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py"
    spec=importlib.util.spec_from_file_location("qat_experiment",qpath)
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    configs=json.loads(Path("models.json").read_text())
    cfg=configs["minilm"]
    recipes=[json.loads(f.read_text()) for f in o.recipe]
    split=recipes[0]["requested_esci_split"]
    if any(r["model"]!="minilm" or r["bits"]!=8 or r["requested_esci_split"]!=split for r in recipes):
        raise ValueError("Use MiniLM 8-bit recipes from the same catalog split")
    offset=split["test_offset"] if o.heldout_offset is None else o.heldout_offset
    opts=argparse.Namespace(cache=o.cache,model="minilm",threads=o.threads,esci_offset=offset,
                            esci_fit=split["fit"],esci_val=split["val"],esci_test=split["test"])
    q,titles,docs,truth,groups=esci_inputs(opts,cfg)
    if o.test_original:
        valid=groups["test"]
    elif o.heldout_offset is None:
        valid=groups["val"]
    else:
        from semantic_relevance import sample
        from wands_transfer import normalized_query
        if abs(offset-split["test_offset"])<split["test"]:
            raise ValueError("Use an offset disjoint from the original test split")
        old,_,_=sample(o.cache,split["fit"],split["val"],split["test"],test_offset=split["test_offset"])
        seen={normalized_query(t) for part in old.values() for t in part["titles"]}
        candidates=[j for j in groups["test"] if normalized_query(q[j]) not in seen]
        valid=sorted(np.random.default_rng(546).choice(candidates,min(o.heldout_queries,len(candidates)),replace=False))
    texts=[q[i] for i in valid]
    folder=o.cache/"models"/("minilm-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    quant_docs=qat.unit(qat.round_rows(docs,127))
    states={"identity":qat.score_ranks(forward_raw(ckpt,tok,cfg,texts,o.threads),quant_docs,127,500)}
    arms={}
    for f,recipe,mode in zip(o.recipe,recipes,o.mode):
        model,_,orig=model_info(ckpt,allow_zero=True)
        rows=dict(zip(layer_norm_parameters(model),[x.copy() for x in orig]))
        del model
        edits=recipe["float_and_quant_fit"][mode]["stored_edits"]
        for x in edits:
            dst=rows[x["tensor"]]
            dst[x["coordinate"]]+=np.float32(x["stored_delta"])
        key=f.name+":"+mode
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            path=Path(tmp)/"edited.onnx"
            assert materialize(ckpt,path,*rows.values())==len(edits)
            states[key]=qat.score_ranks(forward_raw(path,tok,cfg,texts,o.threads),quant_docs,127,500)
        arms[key]={"artifact":f.name,"mode":mode,"stored_weights":len(edits)}
    scorer,sp=assets(o.cache)
    metrics={k:Counter({f:0 for f in ("known_exact","known_irrelevant","head_memberships_changed","candidate_replacements")}) for k in states}
    for n,i in enumerate(valid):
        ids=sorted({int(j) for sets in states.values() for j in sets[n]})
        score,_=rerank([(q[i],titles[j]) for j in ids],scorer,sp,o.threads,want_hidden=False)
        index=dict(zip(ids,map(float,score)))
        reference=list(map(int,states["identity"][n]))
        base_head=set(sorted(reference,key=lambda j:-index[j])[:10])
        for name,ranks in states.items():
            current=list(map(int,ranks[n]))
            top=set(sorted(current,key=lambda j:-index[j])[:10])
            met=metrics[name]
            met["head_memberships_changed"]+=top!=base_head
            met["candidate_replacements"]+=500-len(set(current)&set(reference))
            met["known_exact"]+=sum(truth[i].get(j)==3 for j in top)
            met["known_irrelevant"]+=sum(truth[i].get(j)==0 for j in top)
        if (n+1)%16==0:
            print(f"Reranked {n+1}/{len(valid)} {'validation' if o.heldout_offset is None and not o.test_original else 'test'} queries",flush=True)
    eligible=[k for k,m in metrics.items() if m["known_irrelevant"]<=metrics["identity"]["known_irrelevant"]]
    # Prefer identity on a tie; among alternative patches prefer fewer disturbed candidates.
    winner=max(eligible,key=lambda k:(metrics[k]["known_exact"],-metrics[k]["candidate_replacements"]))
    out={"selection_scope":"Use the original validation queries only, not either test slice. Rescore a shared union of all fixed physical candidate lists. Require no increase in known Irrelevant, choose by known Exact slots with less candidate churn as tie-break.",
         "validation_queries":len(valid),"arms":arms,"metrics":{k:dict(v) for k,v in metrics.items()},"selected":winner}
    if split!={"fit":512,"val":96,"test":256,"test_offset":6750}:
        out.update({"catalog_size":len(titles),"requested_esci_split":split})
    if o.heldout_offset is not None or o.test_original:
        out.pop("selected")
        out.pop("validation_queries")
        out.pop("selection_scope")
        out["scope"]="Compare fixed existing physical recipes, using one shared score map on the original test set. No selection or refitting." if o.test_original else "Compare fixed existing physical recipes, using one shared score map on a deterministic disjoint test sample. No selection or refitting."
        out.update({"heldout_queries":len(valid),"heldout_offset":offset})
        if not o.test_original:
            out["sample_seed"]=546
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    split=p.add_mutually_exclusive_group()
    split.add_argument("--heldout-offset",type=int,help="Compare the locked models on a disjoint test slice, without selecting a new model.")
    split.add_argument("--test-original",action="store_true",help="Compare the locked models on the original test split and catalog; do not select a winner.")
    p.add_argument("--heldout-queries",type=int,default=96)
    p.add_argument("--recipe",type=Path,nargs="+",required=True)
    p.add_argument("--mode",nargs="+",choices=("float_query_training","quantized_query_training"),required=True)
    p.add_argument("--out",type=Path,required=True)
    o=p.parse_args()
    if len(o.mode)!=len(o.recipe):
        p.error("Give a training mode for each recipe.")
    run(o)
