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
from esci_layernorm_select_served import candidate_report, project_judgments, replay_key
from semantic_relevance import sample
from token_two_sided_eligibility import esci_inputs
from wands_transfer import normalized_query
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info
from verifier_cache import assets, prepare, run as rerank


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


def explain_transition(original, edited, scores, labels, head_size=10):
    """Explain a paired head change without recording query strings or product IDs."""
    before={int(j):i+1 for i,j in enumerate(original)}
    after={int(j):i+1 for i,j in enumerate(edited)}
    head=lambda ranks:sorted(ranks,key=lambda j:-scores[j])[:head_size]
    a,b=head(before),head(after)
    ah,bh=set(a),set(b)
    def item(j):
        return {"grade":labels.get(j),"before_retrieval_rank":before.get(j),
                "after_retrieval_rank":after.get(j),"shared_reranker_score":scores[j]}
    return {
        "candidate_replacements":len(before.keys()-after.keys()),
        "arrivals":[item(j) for j in b if j not in ah],
        "departures":[item(j) for j in a if j not in bh],
        "exact_candidate_entries":sum(labels.get(j)==3 for j in after.keys()-before.keys()),
        "exact_candidate_exits":sum(labels.get(j)==3 for j in before.keys()-after.keys()),
        "old_head_cutoff_score":scores[a[-1]],"new_head_cutoff_score":scores[b[-1]]
    }


def replay_fresh_heads(cache, threads, states, texts, titles, truth, progress, cohort="fresh", explain=False, scorer_assets=None):
    """Score one common union per query; preserve rank order on score ties."""
    scorer,tokenizer=assets(cache) if scorer_assets is None else scorer_assets
    key=replay_key(states,texts,titles,truth,scorer,tokenizer,threads)
    rows={name:[] for name in states}
    complete=0
    if progress and progress.exists():
        saved=json.loads(progress.read_text())
        if saved["key"]!=key:
            raise ValueError("Fresh-head checkpoint has different replay inputs")
        rows=saved["rows"]
        complete=len(rows["identity"])
        if set(rows)!=set(states) or complete>len(texts) or any(len(r)!=complete for r in rows.values()):
            raise ValueError("Fresh-head checkpoint is inconsistent")
    prepared=prepare(scorer,tokenizer,threads,want_hidden=False) if complete<len(texts) else None
    for i in range(complete,len(texts)):
        candidates=sorted({int(j) for s in states.values() for j in s[i]})
        scores,_=rerank([(texts[i],titles[j]) for j in candidates],scorer,tokenizer,threads,
                        want_hidden=False,prepared=prepared)
        shared=dict(zip(candidates,map(float,scores)))
        head=lambda rank:set(sorted(map(int,rank),key=lambda j:-shared[j])[:10])
        base=head(states["identity"][i])
        for name,rank in states.items():
            current=head(rank[i])
            rows[name].append([sum(truth[i].get(j)==3 for j in current),
                               sum(truth[i].get(j)==0 for j in current),int(current!=base)])
        if progress and ((i+1)%8==0 or i+1==len(texts)):
            tmp=progress.with_suffix(".partial.json")
            tmp.write_text(json.dumps({"key":key,"rows":rows},separators=(",",":")))
            tmp.replace(progress)
        if (i+1)%16==0:
            print(f"Reranked {i+1}/{len(texts)} {cohort} heads",flush=True)
    base=np.asarray(rows["identity"],dtype=int)
    boot=np.random.default_rng(2027).integers(len(base),size=(2000,len(base)))
    report={}
    for name,r in rows.items():
        values=np.asarray(r,dtype=int)
        dif=values[:,:2]-base[:,:2]
        report[name]={"known_exact":int(values[:,0].sum()),"known_irrelevant":int(values[:,1].sum()),
                      "heads_changed":int(values[:,2].sum()),"mean_delta_per_query":dif.mean(0).tolist(),
                      "paired_interval":np.quantile(dif[boot].mean(1),[.025,.975],axis=0).tolist()}
    out={"queries":len(texts),"statistics_order":["known Exact","known Irrelevant"],"by_arm":report}
    if explain:
        changed=[i for i in range(len(texts)) if any(r[i][2] for r in rows.values())]
        details={k:[] for k in states}
        if changed and prepared is None:
            prepared=prepare(scorer,tokenizer,threads,want_hidden=False)
        for i in changed:
            candidates=sorted({int(j) for s in states.values() for j in s[i]})
            logits,_=rerank([(texts[i],titles[j]) for j in candidates],scorer,tokenizer,threads,
                            want_hidden=False,prepared=prepared)
            scores=dict(zip(candidates,map(float,logits)))
            for arm,r in rows.items():
                if not r[i][2]:
                    continue
                d=explain_transition(states["identity"][i],states[arm][i],scores,truth[i])
                if not d["arrivals"] or not d["departures"]:
                    raise ValueError("Changed head did not reproduce")
                counts=[sum(x["grade"]==g for x in d["arrivals"])-sum(x["grade"]==g for x in d["departures"])
                        for g in (3,0)]
                if counts!=[r[i][k]-rows["identity"][i][k] for k in range(2)]:
                    raise ValueError("Explained grade change differs from matched replay")
                details[arm].append({"cohort_query_ordinal":i+1,**d})
        out["changed_head_attribution"]=details
    return out


def run(o):
    spec=importlib.util.spec_from_file_location("qat",LAB/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec); spec.loader.exec_module(qat)
    r=json.loads(o.recipe.read_text())
    name,split=r["model"],r["requested_esci_split"]
    cfg=json.loads(Path("models.json").read_text())[name]
    args=argparse.Namespace(cache=o.cache,model=name,threads=o.threads,esci_fit=split["fit"],esci_val=split["val"],
                            esci_test=split["test"],esci_offset=split["test_offset"])
    old,old_titles,d,old_truth,parts,old_ids=esci_inputs(args,cfg,include_ids=True)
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
    audit_info=None
    if o.audit_offset is not None:
        lo,hi=o.audit_offset,o.audit_offset+o.audit_window
        if o.audit_window<1 or o.audit_queries<1 or any(
            lo < offset+split["test"] and offset < hi for offset in (split["test_offset"],o.fresh_offset)
        ):
            raise ValueError("Audit window must be nonempty and disjoint from both benchmark offsets")
        obj,_,_,audit_ids=sample(o.cache,split["fit"],split["val"],o.audit_window,
                                  test_offset=lo,return_ids=True)
        audit=obj["test"]
        audit_truth=project_judgments(audit,audit_ids,ids)
        seen.update(normalized_query(t) for t in fresh["titles"])
        eligible=[i for i,t in enumerate(audit["titles"]) if normalized_query(t) not in seen
                  and len(audit_truth[i])>=3 and 3 in audit_truth[i].values()]
        chosen=sorted(np.random.default_rng(2849).choice(eligible,min(len(eligible),o.audit_queries),replace=False))
        if not chosen:
            raise ValueError("No audit query met the fixed-index coverage rule")
        queries["audit"]=[audit["titles"][i] for i in chosen]
        labels["audit"]=[audit_truth[i] for i in chosen]
        audit_info={"offset":lo,"window":o.audit_window,"coverage_eligible_queries":len(eligible),
                    "seed":2849,"unchanged_catalog":True,
                    "selection":"At least three in-index judgments including one Exact; no retrieval outcomes used.",
                    "selected_total_known_exact":sum(int(np.sum(audit["labels"][i]==3)) for i in chosen)}
    levels=(1<<(r["bits"]-1))-1
    docs=qat.unit(qat.round_rows(d_union,levels))
    del d_union
    folder=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    graph,_,v=model_info(ckpt,allow_zero=True)
    baseline=dict(zip(layer_norm_parameters(graph),v))
    del graph
    fit_report=json.loads(o.fit_report.read_text()) if o.fit_report else None
    if fit_report is not None:
        if fit_report["catalog_size"]!=len(ids):
            raise ValueError("Fit report used a different catalog")
        edits={"identity":[], **{label:blob["stored_edits"] for label,blob in fit_report["methods"].items()}}
    else:
        if not o.masks:
            raise ValueError("Provide masks or a locked fit report")
        stored=r["float_and_quant_fit"][o.mode]["stored_edits"]
        if any(m<=0 or m>=(1<<len(stored)) for m in o.masks):
            raise ValueError("A nonzero stored-coordinate mask is required per arm")
        edits={"identity":[], **{
            "mask-"+str(mask):[e for j,e in enumerate(stored) if mask&(1<<j)]
            for mask in o.masks
        }}
    states={part:{} for part in queries}
    arms={}
    for label,coords in edits.items():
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
    if audit_info is not None:
        out["audit_sampling"]=audit_info
    if fit_report is not None:
        out["locked_fit_report"]=o.fit_report.name
        for cohort in ("original","fresh"):
            if out["query_cohorts"][cohort]["candidate_metrics"]!=fit_report["held_out"][cohort]["metrics"]:
                raise ValueError(f"Candidate replay differs from the locked fit report: {cohort}")
    head_actions=(("original",o.replay_original_heads),("fresh",o.replay_fresh_heads),("audit",o.replay_audit_heads))
    if o.replay_audit_heads and audit_info is None:
        raise ValueError("Audit heads require an audit offset")
    if any(enabled for _,enabled in head_actions):
        title_by_id=dict(zip(fresh_ids,fresh_titles))
        title_by_id.update(zip(old_ids,old_titles))
        titles=[title_by_id[j] for j in ids]
        for cohort,enabled in head_actions:
            if not enabled:
                continue
            progress=o.progress
            if progress and sum(enabled for _,enabled in head_actions)>1:
                progress=progress.with_name(progress.stem+"-"+cohort+progress.suffix)
            out[cohort+"_heads"]=replay_fresh_heads(o.cache,o.threads,states[cohort],queries[cohort],
                                                   titles,labels[cohort],progress,cohort,o.explain_changed_heads)
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    selection=p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--masks",nargs="+",type=int)
    selection.add_argument("--fit-report",type=Path)
    p.add_argument("--fresh-offset",type=int,default=5500)
    p.add_argument("--fresh-queries",type=int,default=96)
    p.add_argument("--replay-fresh-heads",action="store_true")
    p.add_argument("--replay-original-heads",action="store_true")
    p.add_argument("--audit-offset",type=int)
    p.add_argument("--audit-window",type=int,default=1024)
    p.add_argument("--audit-queries",type=int,default=192)
    p.add_argument("--replay-audit-heads",action="store_true")
    p.add_argument("--explain-changed-heads",action="store_true")
    p.add_argument("--progress",type=Path)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
