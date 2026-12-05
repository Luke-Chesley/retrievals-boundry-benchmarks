"""Run a locked four-arm scalar test on disjoint Spanish queries with fixed-index judgments."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark import encode
from semantic_relevance import sample
from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG, ENCODER_SHA, MODEL, catalogue, check_asset, forward_raw, layer_norm_parameters, model_info, qat,
)
from experiments.quantized_weight_edit.esci_multilingual_scalar_reindex import (
    cached_patch, evaluate_towers, reindex,
)


def project(fresh, ids, frozen_ids, min_judged=2):
    """Keep a fixed-index Exact coverage floor; never use scores or treatment outcomes."""
    frozen={pid:i for i,pid in enumerate(frozen_ids)}
    chosen=[]; truth=[]; extra=[]
    for i,(row,labels) in enumerate(zip(fresh["idx"],fresh["labels"])):
        judged={ids[int(j)]:int(g) for j,g in zip(row,labels) if g>=0}
        on_index={frozen[pid]:g for pid,g in judged.items() if pid in frozen}
        exact_on=sum(g==3 for g in on_index.values())
        if len(on_index)<min_judged or not exact_on:
            continue
        chosen.append(i); truth.append(on_index)
        extra.append((len(judged),len(on_index),sum(g==3 for g in judged.values()),exact_on))
    return chosen,truth,extra


def append_catalog(frozen_ids,frozen_titles,fresh_ids,fresh_titles):
    """Preserve incumbent row IDs exactly; append previously unseen products once."""
    if len(frozen_ids)!=len(frozen_titles) or len(fresh_ids)!=len(fresh_titles):
        raise ValueError("Title and product mappings differ")
    book=dict(zip(frozen_ids,frozen_titles))
    if len(book)!=len(frozen_ids) or len(set(fresh_ids))!=len(fresh_ids):
        raise ValueError("Duplicate IDs within a catalog")
    idx=list(frozen_ids)
    extra=[]
    for pid,title in zip(fresh_ids,fresh_titles):
        if pid in book:
            if book[pid]!=title:
                raise ValueError("Shared title changed")
            continue
        idx.append(pid); extra.append(title)
    return idx,extra


def encode_additions(o,titles,key,tag):
    if not titles:
        raise ValueError("Expected fresh titles outside the original index")
    order=sorted(range(len(titles)),key=lambda i:(len(titles[i]),i))
    chunks=[]
    for start in range(0,len(titles),2048):
        chunks.append(encode(o.cache,key,CFG,[titles[i] for i in order[start:start+2048]],
                             False,64,o.threads,96,tag))
        print(f"{tag} complete {min(start+2048,len(titles))}/{len(titles)}",flush=True)
    values=np.concatenate(chunks)
    rows=np.empty_like(values)
    rows[order]=values
    return qat.unit(qat.round_rows(rows,127))


GRADE_NAMES=("irrelevant","complement","substitute","exact","unjudged")


def capped_ranks(before,after,cap):
    """Use the edited list's first arrivals and evict the weakest baseline-rank exits."""
    if cap<0 or before.shape!=after.shape:
        raise ValueError("Invalid cap or retrieval shape")
    result=before.copy()
    for i,(base,edit) in enumerate(zip(before,after)):
        x,y=set(base),set(edit)
        entrants=[j for j in edit if j not in x][:cap]
        exits=[k for k in range(len(base)-1,-1,-1) if base[k] not in y][:len(entrants)]
        result[i,exits]=entrants
    return result


def membership_flows(before,after,truth):
    """Aggregate known and unjudged arrivals/exits, without identifiers."""
    arrivals=np.zeros(len(GRADE_NAMES),int)
    departures=np.zeros_like(arrivals)
    r_in=[]; r_out=[]
    for a,b,y in zip(before,after,truth):
        pre,post=set(a),set(b)
        for j,item in enumerate(a,1):
            if item not in post:
                departures[y.get(item,4)]+=1; r_out.append(j)
        for j,item in enumerate(b,1):
            if item not in pre:
                arrivals[y.get(item,4)]+=1; r_in.append(j)
    if len(r_in)!=len(r_out):
        raise ValueError("Not a matched fixed-size candidate set")
    cuts=lambda v:np.quantile(v,[.1,.5,.9]).tolist() if v else None
    return {"arrivals":dict(zip(GRADE_NAMES,arrivals.tolist())),
            "departures":dict(zip(GRADE_NAMES,departures.tolist())),
            "arrival_rank_p10_p50_p90":cuts(r_in),"departure_rank_p10_p50_p90":cuts(r_out)}


def candidate_audit(ranks,truth,report):
    from fit_boundary_margin_lp import candidate_report
    baseline=ranks["identity"]
    audit={}
    for name,changed in ranks.items():
        if name=="identity": continue
        controls={"identity":baseline,"unbounded":changed}
        for cap in (1,2,4):
            controls[f"cap_{cap}"]=capped_ranks(baseline,changed,cap)
        if not np.array_equal(np.sort(capped_ranks(baseline,changed,baseline.shape[1]),axis=1),
                              np.sort(changed,axis=1)):
            raise ValueError("A full cap must recover every edited candidate set")
        stats=candidate_report(qat,controls,truth,range(len(truth)))
        if stats["by_arm"]["unbounded"]!=report["by_arm"][name]:
            raise ValueError("Unbounded arm differs from the locked candidate report")
        keep=[0,1,3]
        by={}
        for arm,b in stats["by_arm"].items():
            if arm=="identity": continue
            by[arm]={"candidate_lists_changed":b["candidate_lists_changed"],"candidate_replacements":b["candidate_replacements"],
                     "deltas":[b["delta"][j] for j in keep],
                     "paired_intervals":[[x[j] for j in keep] for x in b["paired_interval"]],
                     "membership_flows":membership_flows(baseline,controls[arm],truth)}
        audit[name]=by
    return {"statistics":["Exact recall@500","Substitute recall@500","Mean Irrelevant in top500"],"by_tower":audit}

def run(o):
    from fit_boundary_margin_lp import candidate_report
    cfg_path=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    enc,tok=cfg_path/"model.onnx",cfg_path/"tokenizer.json"
    for f,sha in zip((enc,tok),ENCODER_SHA): check_asset(f,sha)
    original=json.loads(o.locked.read_text())
    if original["revision"]!=CFG["revision"]:
        raise ValueError("Locked model revision differs")
    edit=original["by_locale"]["es"]["stored_edit"]
    frozen,original_titles,_,frozen_ids=sample(o.cache,288,96,192,return_ids=True,locale="es")
    queries,d0,_,_,titles=catalogue(o,"es")
    if titles!=original_titles or queries["test"]!=frozen["test"]["titles"]:
        raise ValueError("Frozen index identity or official cohort mismatch")
    data,fresh_titles,_,fresh_ids=sample(o.cache,0,0,o.count,test_offset=o.offset,return_ids=True,locale="es")
    fresh=data["test"]
    left=set().union(*(p["qkeys"] for p in frozen.values()))
    if left.intersection(fresh["qkeys"]):
        raise ValueError("Fresh window overlaps a previously used query")
    scoring_ids,additions=append_catalog(frozen_ids,titles,fresh_ids,fresh_titles) if o.union else (frozen_ids,[])
    ix,truth,coverage=project(fresh,fresh_ids,scoring_ids)
    if not ix:
        raise ValueError("No fresh query has two in-index labels including an Exact")
    print(f"Judgment coverage: {len(ix)}/{len(fresh['titles'])} queries eligible; {len(additions)} added titles",flush=True)
    texts=[fresh["titles"][i] for i in ix]
    m,p,(gamma,beta)=model_info(enc,allow_zero=True)
    tensor,_=layer_norm_parameters(m)
    del m,p
    key,patch,token=cached_patch(o.cache,enc,tok,gamma,beta,tensor,edit)
    d1=reindex(o,titles,key)
    if o.union:
        baseline_add=encode_additions(o,additions,MODEL,"esci-scalar-fresh-union-identity")
        changed_add=encode_additions(o,additions,key,"esci-scalar-fresh-union-edited")
        d0=np.concatenate((d0,baseline_add),axis=0)
        d1=np.concatenate((d1,changed_add),axis=0)
    q0=forward_raw(enc,tok,CFG,texts,o.threads)
    q1=forward_raw(patch,token,CFG,texts,o.threads)
    ranks=evaluate_towers(q0,q1,d0,d1)
    result={"scope":"Fresh official Spanish query window disjoint from locked fit/validation/test, original frozen product index. Apply identical four locked physical arms. Eligibility requires at least two projected known judgments and one in-index known Exact; this is conditional on index coverage, not the full test population.",
            "locked_case":o.locked.name,"offset":o.offset,"window_size":o.count,"canonical_rows_available":len(fresh["titles"]),
            "eligible_queries":len(ix),"title_rows":len(titles),"stored_edit":edit,
            "coverage_fields":["judged_total","judged_inside_index","exact_total","exact_inside_index"],
            "eligible_judgment_counts":[sum(row[j] for row in coverage) for j in range(4)],
            "test_candidate_metrics":candidate_report(qat,ranks,truth,range(len(ix)))}
    if o.union:
        result["scope"]="Fresh official Spanish query window disjoint from locked fit/validation/test. Append all available judged titles in that fresh window, regardless of grade. The expanded catalog is identical across compared arms; existing title vectors are unchanged within each tower. No weight or hyperparameter adjustment. Cohort requires two known judgments and at least one known Exact."
        result["original_title_rows"]=len(titles)
        result["title_rows"]=len(scoring_ids)
        result["added_title_rows"]=len(additions)
        result["fixed_index_eligible_queries_from_same_window"]=len(project(fresh,fresh_ids,frozen_ids)[0])
    if o.head_out:
        from esci_matched_catalog import replay_fresh_heads
        from benchmark import download
        from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import RANKER, RANKER_REV, assets
        from experiments.quantized_weight_edit.esci_multilingual_reranker_batch_audit import FLOAT_SHA
        if not o.union or result!=json.loads(o.out.read_text()):
            raise ValueError("Use the locked expanded catalog and its identical query cohort")
        scorer,stok=assets(o.cache)
        fp32=scorer.with_name("ranker-float.onnx")
        download(f"https://huggingface.co/{RANKER}/resolve/{RANKER_REV}/onnx/model.onnx",fp32)
        check_asset(fp32,FLOAT_SHA)
        # Hash the text before looking at scores or judgments, then restore original cohort order.
        ids=sorted(sorted(range(len(texts)),key=lambda j: hashlib.sha256(
            ("esci-scalar-expanded-heads-v1:"+texts[j].casefold().strip()).encode()).digest())[:32])
        progress=o.cache/f"esci-scalar-fresh-union-fp32-heads-{o.offset}-{o.count}.json"
        h=replay_fresh_heads(o.cache,o.threads,{k:v[ids] for k,v in ranks.items()},[texts[i] for i in ids],
                             titles+additions,[truth[i] for i in ids],progress,"esci_scalar_fresh_union_fp32",True,
                             (fp32,stok))
        result={"scope":"32 fixed-hash queries from the locked fresh expanded catalog; same FP32 candidate union across all four arms. No score or grade based query selection.",
                "source":o.out.name,"full_queries":len(texts),"title_rows":len(scoring_ids),"reranker":RANKER,
                "revision":RANKER_REV,"fp32_sha256":FLOAT_SHA,"head_replay":h}
        o.out=o.head_out
    if o.audit_out:
        if result!=json.loads(o.out.read_text()):
            raise ValueError("Candidate outcomes differ from the locked four-arm report")
        result={"scope":"Post-hoc fixed 1, 2, 4 replacement caps, no policy selection. Select arrivals by edited rank and exits by weakest original rank, among items the full patch would swap. Membership metrics only; within-set order is not evaluated. Treat unknown judgments separately.",
                "source":o.out.name,"queries":len(ix),"title_rows":len(scoring_ids),
                **candidate_audit(ranks,truth,result["test_candidate_metrics"])}
        o.out=o.audit_out
    temp=o.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--count",type=int,default=384)
    p.add_argument("--offset",type=int,default=192)
    p.add_argument("--union",action="store_true",help="Append all fresh titles without grade filtering")
    p.add_argument("--locked",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--audit-out",type=Path,help="Compare fixed replacement caps and annotate membership flow; --out is a locked report")
    modes.add_argument("--head-out",type=Path,help="Rerank 32 fixed-hash fresh queries with FP32; --out is a locked report")
    o=p.parse_args()
    if o.offset<192 or o.count<1: p.error("Choose a positive window disjoint from the official 192-query lock")
    run(o)
