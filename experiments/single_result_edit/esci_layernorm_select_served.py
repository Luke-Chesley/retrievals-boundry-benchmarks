"""Choose an already fitted sparse patch by validation cross-encoder head quality."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from token_two_sided_eligibility import esci_inputs
from verifier_cache import BATCH, BLOCK, TOKENS, assets, prepare, run as rerank
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def project_judgments(fresh, fresh_ids, reference_ids):
    """Translate label IDs into the frozen index; never promote an absent item."""
    mapping={key:j for j,key in enumerate(reference_ids)}
    return [{mapping[fresh_ids[j]]:int(y) for j,y in zip(ix,labels)
             if y>=0 and fresh_ids[j] in mapping}
            for ix,labels in zip(fresh["idx"],fresh["labels"])]


def candidate_report(qat,states,truth,valid):
    boot=np.random.default_rng(229).integers(len(valid),size=(1000,len(valid)))
    orig=states["identity"]
    read=lambda ranks: np.column_stack((qat.measure(ranks,truth,valid),
                                        qat.graded_retrieval(ranks,truth,valid)))
    reference=read(orig)
    report={}
    for name,ranks in states.items():
        met=read(ranks)
        diff=met-reference
        counts=[500-len(set(x)&set(y)) for x,y in zip(orig,ranks)]
        report[name]={"values":met.mean(0).tolist(),"delta":diff.mean(0).tolist(),
                      "paired_interval":np.quantile(diff[boot].mean(1),[.025,.975],axis=0).tolist(),
                      "candidate_lists_changed":sum(x>0 for x in counts),"candidate_replacements":sum(counts)}
    return {"metrics":["Exact recall@500","Substitute recall@500","Judged nDCG@10",
                       "Mean Irrelevant in top500","Judged nDCG@500"],
            "denominator_scope":"Use judgments on products present in the physical index; a query without any judged positive has zero recall.",
            "by_arm":report}


def replay_key(states,texts,titles,judgments,scorer,tokenizer,threads):
    """Bind a progress checkpoint to the actual query/candidate replay inputs."""
    digest=hashlib.sha256()
    digest.update(json.dumps([TOKENS,BATCH,BLOCK,threads,texts,titles,judgments],
                             ensure_ascii=False,separators=(",",":"),sort_keys=True).encode())
    for path in (scorer,tokenizer):
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f,"sha256").digest())
    for name,ids in sorted(states.items()):
        digest.update(name.encode()+b"\0")
        digest.update(np.asarray(ids,dtype="<i8").tobytes())
    return digest.hexdigest()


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
    catalog_offset=split["test_offset"] if o.freeze_catalog else offset
    opts=argparse.Namespace(cache=o.cache,model="minilm",threads=o.threads,esci_offset=catalog_offset,
                            esci_fit=split["fit"],esci_val=split["val"],esci_test=split["test"])
    q,titles,docs,truth,groups,reference_ids=esci_inputs(opts,cfg,include_ids=True)
    coverage=None
    if o.test_original:
        valid=groups["test"]
    elif o.heldout_offset is None:
        valid=groups["val"]
    else:
        from semantic_relevance import sample
        from wands_transfer import normalized_query
        if abs(offset-split["test_offset"])<split["test"]:
            raise ValueError("Use an offset disjoint from the original test split")
        if o.freeze_catalog:
            seen={normalized_query(t) for t in q}
            new,_,_,fresh_ids=sample(o.cache,split["fit"],split["val"],split["test"],
                                      test_offset=offset,return_ids=True)
            fresh=new["test"]
            q=list(fresh["titles"])
            if len(reference_ids)!=len(titles):
                raise ValueError("Reference product IDs do not match the physical index size")
            truth=project_judgments(fresh,fresh_ids,reference_ids)
            groups={"test":range(len(q))}
        else:
            old,_,_=sample(o.cache,split["fit"],split["val"],split["test"],test_offset=split["test_offset"])
            seen={normalized_query(t) for part in old.values() for t in part["titles"]}
        candidates=[j for j in groups["test"] if normalized_query(q[j]) not in seen]
        valid=sorted(np.random.default_rng(546).choice(candidates,min(o.heldout_queries,len(candidates)),replace=False))
        if o.freeze_catalog:
            coverage={"known_exact_in_index":sum(sum(y==3 for y in truth[i].values()) for i in valid),
                      "all_known_exact":sum(int(np.sum(fresh["labels"][i]==3)) for i in valid),
                      "queries_with_any_known_exact_in_index":sum(3 in truth[i].values() for i in valid)}
    texts=[q[i] for i in valid]
    folder=o.cache/"models"/("minilm-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    quant_docs=qat.unit(qat.round_rows(docs,127))
    del docs
    states={"identity":qat.score_ranks(forward_raw(ckpt,tok,cfg,texts,o.threads),quant_docs,127,500)}
    arms={}
    model,_,orig=model_info(ckpt,allow_zero=True)
    original=dict(zip(layer_norm_parameters(model),orig))
    del model
    arms_parts=o.parts or ["both"]*len(o.recipe)
    arms_masks=o.masks or [-1]*len(o.recipe)
    for f,recipe,mode,part,mask in zip(o.recipe,recipes,o.mode,arms_parts,arms_masks):
        rows={name:value.copy() for name,value in original.items()}
        edits=recipe["float_and_quant_fit"][mode]["stored_edits"]
        if part!="both":
            suffix=".weight" if part=="scale_only" else ".bias"
            edits=[x for x in edits if x["tensor"].endswith(suffix)]
        if mask!=-1:
            if part!="both" or not 0<mask<(1<<len(edits)):
                raise ValueError("Use a nonempty stored-coordinate subset mask without a family override")
            edits=[x for j,x in enumerate(edits) if mask&(1<<j)]
        for x in edits:
            dst=rows[x["tensor"]]
            dst[x["coordinate"]]+=np.float32(x["stored_delta"])
        key=f.name+":"+mode
        if part!="both":
            key+=":"+part
        if mask!=-1:
            key+=":mask-"+str(mask)
        if key in states:
            raise ValueError("Duplicate physical arm")
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            path=Path(tmp)/"edited.onnx"
            assert materialize(ckpt,path,*rows.values())==len(edits)
            states[key]=qat.score_ranks(forward_raw(path,tok,cfg,texts,o.threads),quant_docs,127,500)
        arms[key]={"artifact":f.name,"mode":mode,"stored_weights":len(edits)}
        if part!="both":
            arms[key]["retained_family"]=part
        if mask!=-1:
            arms[key]["retained_coordinate_mask"]=mask
            arms[key]["stored_edits"]=edits
    source_queries=len(valid)
    if o.changed_exact_only:
        exact=lambda ranks,i:{int(j) for j in ranks if truth[i].get(int(j))==3}
        active=[n for n,i in enumerate(valid)
                if any(exact(rows[n],i)!=exact(states["identity"][n],i) for rows in states.values())]
        valid=[valid[n] for n in active]
        texts=[texts[n] for n in active]
        states={name:rows[active] for name,rows in states.items()}
        if not valid:
            out={"scope":"Conditional diagnostic: no paired queries had a known Exact candidate admission or eviction.",
                 "source_queries":source_queries,"evaluated_queries":0,"arms":arms}
            o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
            return
    if o.candidates_only:
        out={"scope":"First-stage metrics only, using locked physical models; no reranking or selection.",
             "queries":len(valid),"catalog_size":len(titles),"catalog_offset":catalog_offset,"query_offset":offset,
             "judgment_coverage":coverage,"requested_esci_split":split,"arms":arms,
             "candidate_metrics":candidate_report(qat,states,truth,valid)}
        o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
        return
    scorer,sp=assets(o.cache)
    metrics={k:Counter({f:0 for f in ("known_exact","known_irrelevant","head_memberships_changed","candidate_replacements")}) for k in states}
    if o.changed_exact_only:
        for m in metrics.values():
            m.update({"known_exact_head_admissions_from_new_candidates":0,
                      "known_exact_head_admissions_from_existing_candidates":0,
                      "known_exact_head_evictions":0})
    paired={k:[] for k in states}
    complete=0
    if o.progress:
        resume_key=replay_key(states,texts,titles,[truth[i] for i in valid],scorer,sp,o.threads)
        if o.changed_exact_only:
            resume_key+=":known-exact-changes"
        if o.progress.exists():
            saved=json.loads(o.progress.read_text())
            if saved["key"]!=resume_key:
                raise ValueError("Progress file belongs to a different replay")
            complete=saved["queries_completed"]
            metrics={k:Counter(v) for k,v in saved["metrics"].items()}
            paired=saved["paired"]
            if not 0<=complete<=len(valid) or set(metrics)!=set(states) or any(len(paired[k])!=complete for k in states):
                raise ValueError("Progress file is inconsistent")
    prepared=prepare(scorer,sp,o.threads,want_hidden=False) if complete<len(valid) else None
    for n,i in enumerate(valid):
        if n<complete:
            continue
        ids=sorted({int(j) for sets in states.values() for j in sets[n]})
        score,_=rerank([(q[i],titles[j]) for j in ids],scorer,sp,o.threads,want_hidden=False,prepared=prepared)
        index=dict(zip(ids,map(float,score)))
        reference=list(map(int,states["identity"][n]))
        reference_set=set(reference)
        base_head=set(sorted(reference,key=lambda j:-index[j])[:10])
        for name,ranks in states.items():
            current=list(map(int,ranks[n]))
            top=set(sorted(current,key=lambda j:-index[j])[:10])
            met=metrics[name]
            met["head_memberships_changed"]+=top!=base_head
            met["candidate_replacements"]+=500-len(set(current)&reference_set)
            exact=sum(truth[i].get(j)==3 for j in top)
            irrelevant=sum(truth[i].get(j)==0 for j in top)
            met["known_exact"]+=exact
            met["known_irrelevant"]+=irrelevant
            if o.changed_exact_only:
                entered={j for j in top-base_head if truth[i].get(j)==3}
                met["known_exact_head_admissions_from_new_candidates"]+=len(entered-reference_set)
                met["known_exact_head_admissions_from_existing_candidates"]+=len(entered&reference_set)
                met["known_exact_head_evictions"]+=sum(truth[i].get(j)==3 for j in base_head-top)
            paired[name].append((exact,irrelevant))
        if o.progress and ((n+1)%8==0 or n+1==len(valid)):
            tmp=o.progress.with_suffix(".partial.json")
            tmp.write_text(json.dumps({"key":resume_key,"queries_completed":n+1,
                                       "metrics":metrics,"paired":paired},sort_keys=True,separators=(",",":"))+"\n")
            tmp.replace(o.progress)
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
    if o.freeze_catalog:
        out.update({"catalog_offset":catalog_offset,"catalog_size":len(titles),"judgment_coverage":coverage})
    if o.changed_exact_only:
        out["source_queries"]=source_queries
        out["scope"]="Conditional diagnostic: rerank only test queries with a known Exact candidate admission or eviction versus identity under any arm. Not a population estimate."
    if o.with_candidate_metrics:
        out["candidate_metrics"]=candidate_report(qat,states,truth,valid)
    if o.with_intervals:
        boot=np.random.default_rng(229).integers(len(valid),size=(1000,len(valid)))
        baseline=np.asarray(paired["identity"])
        out["paired_head_per_query"]={}
        for name, rows in paired.items():
            diff=np.asarray(rows)-baseline
            out["paired_head_per_query"][name]=dict(zip(("known_exact","known_irrelevant"),(
                {"delta":float(col.mean()),"interval":np.quantile(col[boot].mean(1),[.025,.975]).tolist()}
                for col in diff.T)))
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
    p.add_argument("--freeze-catalog",action="store_true",help="Keep the original product index on a fresh offset; remap labels by product ID.")
    p.add_argument("--with-intervals",action="store_true",help="Add paired query bootstrap intervals for final known slot counts.")
    p.add_argument("--with-candidate-metrics",action="store_true",help="Record matched first-stage metrics in the reranker report.")
    p.add_argument("--candidates-only",action="store_true",help="Measure first-stage rankings without running the cross-encoder.")
    p.add_argument("--progress",type=Path,help="Optional local progress file for resumable reranking with identical inputs.")
    p.add_argument("--changed-exact-only",action="store_true",help="Diagnose the heads of test queries with at least one known Exact candidate membership change.")
    p.add_argument("--recipe",type=Path,nargs="+",required=True)
    p.add_argument("--mode",nargs="+",choices=("float_query_training","quantized_query_training"),required=True)
    p.add_argument("--parts",nargs="+",choices=("both","scale_only","bias_only"),help="Optionally hold fixed a family of stored weights per recipe.")
    p.add_argument("--masks",nargs="+",type=int,help="Optionally keep a bit-mask subset of each recipe's stored coordinates; use -1 for all.")
    p.add_argument("--out",type=Path,required=True)
    o=p.parse_args()
    if len(o.mode)!=len(o.recipe):
        p.error("Give a training mode for each recipe.")
    if o.parts is not None and len(o.parts)!=len(o.recipe):
        p.error("Give a retained family for each recipe.")
    if o.masks is not None and len(o.masks)!=len(o.recipe):
        p.error("Give a positional coordinate mask for each recipe.")
    if o.freeze_catalog and o.heldout_offset is None:
        p.error("--freeze-catalog requires --heldout-offset")
    if o.candidates_only and not (o.test_original or o.heldout_offset is not None):
        p.error("--candidates-only requires an explicit test split; it does not select")
    if o.changed_exact_only and (o.candidates_only or not (o.test_original or o.heldout_offset is not None)):
        p.error("--changed-exact-only requires a held-out cross-encoder replay")
    run(o)
