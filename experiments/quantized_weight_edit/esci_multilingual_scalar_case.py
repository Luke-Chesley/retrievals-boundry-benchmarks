"""One physical LayerNorm scale for a fit-only multilingual semantic retrieval miss."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG, MODEL, ENCODER_SHA, catalogue, check_asset, assets, qat,
    forward_raw, model_info, materialize, layer_norm_parameters,
)

DOSES=(.002,.004,.008,.016,.032,.064,.10,.16)


def head(ranks, scores):
    return sorted(map(int,ranks),key=lambda j:-scores[j])[:10]


def grade_counts(h, labels):
    return tuple(sum(labels.get(j)==g for j in h) for g in (3,2,0))


def classify(known, old, new):
    before,after=set(map(int,old)),set(map(int,new))
    return {"slots":len(before-after),
            "known_exact_removed":sum(known.get(j)==3 for j in before-after),
            "known_substitute_removed":sum(known.get(j)==2 for j in before-after),
            "known_irrelevant_added":sum(known.get(j)==0 for j in after-before)}


def slate_scores(text,titles,states,paths,threads,prepared):
    from verifier_cache import run as rerank
    ids=sorted({int(j) for state in states for j in state})
    y,_=rerank([(text,titles[j]) for j in ids],*paths,threads,want_hidden=False,prepared=prepared)
    return dict(zip(ids,map(float,y)))


def targets(ranks,truth):
    return sorted((pos,i,int(item)) for i,r in enumerate(ranks)
                  for pos,item in enumerate(r[500:560],501)
                  if truth[i].get(int(item))==3)


def draft_candidates(base_raw, hidden, docs, original, item, label, gamma):
    from fit_boundary_margin_lp import margin_gradient
    rounded=qat.round_rows(base_raw[None,:],127)[0]
    margin,jac=margin_gradient(rounded,qat.unit(rounded),hidden,docs[[item]]-docs[int(original[499])])
    grad=jac[0]
    columns=np.argsort(-np.abs(grad),kind="stable")[:32]
    directions=[(int(j),float(d*(1 if grad[j]>=0 else -1))) for j in columns for d in DOSES if grad[j]!=0]
    raw=np.repeat(base_raw[None,:],len(directions),axis=0)
    j=np.array([x[0] for x in directions],dtype=int)
    value=np.array([x[1] for x in directions],np.float32)
    # Simulate the exact float32 storage step; affine final LayerNorm, before int8 rounding.
    value=(gamma[j]+value).astype(gamma.dtype)-gamma[j]
    raw[np.arange(len(raw)),j]+=hidden[j]*value
    ranks=qat.score_ranks(raw,docs,127,500)
    passing=[]
    for (j,_),delta,r in zip(directions,value,ranks):
        if item in r:
            audit=classify(label,original,r)
            passing.append((audit,float(delta),j,r))
    # Guard known relevant incumbents first, then negative admissions, churn, and dose.
    passing.sort(key=lambda x:(x[0]["known_exact_removed"],x[0]["known_substitute_removed"],
                               x[0]["known_irrelevant_added"],x[0]["slots"],abs(x[1]),x[2]))
    return passing,{"margin_before":float(margin[0]),"tested_proposals":len(directions),
                    "candidate_crossing_proposals":len(passing),"support_width":len(columns),
                    "proposal_doses":DOSES}


def find_case(o, locale, inputs, ckpt,tok,gamma,beta,tensor,paths,prepared):
    texts,docs,labels,_,titles=inputs
    q=texts["fit"]
    base=forward_raw(ckpt,tok,CFG,q,o.threads)
    ranks=qat.score_ranks(base,docs,127,560)
    trials=targets(ranks,labels["fit"])[:o.case_limit]
    logs=[]
    for ordinal,(old_pos,i,item) in enumerate(trials,1):
        original=ranks[i,:500]
        truth=labels["fit"][i]
        counterfactual=np.r_[original[:-1],item]
        scores=slate_scores(q[i],titles,[original,counterfactual],paths,o.threads,prepared)
        oldh,ideal=head(original,scores),head(counterfactual,scores)
        old,after=grade_counts(oldh,truth),grade_counts(ideal,truth)
        row={"case_order":ordinal,"fit_query_ordinal":i+1,"old_retrieval_rank":old_pos,
             "controlled_single_insertion_top10_grade_counts_before":old,
             "controlled_single_insertion_top10_grade_counts_after":after}
        logs.append(row)
        if after[0]<=old[0] or after[2]>old[2]:
            continue
        # Certify the original and physically edited encoders in the SAME isolated batch.
        # The full fit batch only supplies the rank-ordered known-Exact shortlist.
        iso=forward_raw(ckpt,tok,CFG,[q[i]],o.threads)
        iso_rank=qat.score_ranks(iso,docs,127,560)[0]
        row["unpatched_isolated_order_matches_fit_batch"]=bool(np.array_equal(iso_rank[:500],original))
        row["baseline_rebatch_replacements"]=len(set(iso_rank[:500])-set(original))
        if item not in iso_rank[500:560]:
            row["isolated_baseline_outside_requested_window"]=True
            continue
        iso_pos=iso_rank.tolist().index(item)+1
        original=iso_rank[:500]
        revised=np.r_[original[:-1],item]
        iso_scores=slate_scores(q[i],titles,[original,revised],paths,o.threads,prepared)
        orig_grade=grade_counts(head(original,iso_scores),truth)
        inserted_grade=grade_counts(head(revised,iso_scores),truth)
        row["isolated_controlled_insertion"]={"identity":orig_grade,"inserted":inserted_grade,
                                              "old_retrieval_rank":iso_pos}
        if inserted_grade[0]<=orig_grade[0] or inserted_grade[2]>orig_grade[2]:
            continue
        _,hidden=forward_raw(ckpt,tok,CFG,[q[i]],o.threads,return_normalized=True)
        proposals,search=draft_candidates(iso[0],hidden[0],docs,original,item,truth,gamma)
        row.update(search)
        if not proposals:
            continue
        checks=[]
        with tempfile.TemporaryDirectory(dir=o.cache) as td:
            path=Path(td)/"checkpoint.onnx"
            for _,delta,col,_approx in proposals[:o.physical_limit]:
                v=gamma.copy()
                v[col]+=np.float32(delta)
                assert materialize(ckpt,path,v,beta)==1
                out=forward_raw(path,tok,CFG,[q[i]],o.threads)
                edited=qat.score_ranks(out,docs,127,500)[0]
                audit=classify(truth,original,edited)
                a={"coordinate":col,"stored_delta":float(v[col]-gamma[col]),
                   "candidate_changes":audit,"actual_entry":bool(item in edited)}
                checks.append(a)
                if item not in edited or audit["known_exact_removed"] or audit["known_irrelevant_added"]:
                    continue
                shared=slate_scores(q[i],titles,[original,edited],paths,o.threads,prepared)
                h0,h1=head(original,shared),head(edited,shared)
                old,new=grade_counts(h0,truth),grade_counts(h1,truth)
                a["head_known_grade_totals"]={"identity":old,"edited":new}
                if item not in h1 or new[0]<=old[0] or new[2]>old[2]:
                    continue
                stored={"tensor":tensor,"coordinate":col,"stored_delta":float(v[col]-gamma[col])}
                target={"before_retrieval_rank":iso_pos,"fit_batch_retrieval_rank":old_pos,
                        "after_retrieval_rank":edited.tolist().index(item)+1,
                        "after_rerank_rank":h1.index(item)+1,"fit_query_ordinal":i+1,
                        "fit_case_order":ordinal,"candidate_changes":audit,"head_known_grade_totals":a["head_known_grade_totals"]}
                target["baseline_rebatch_replacements"]=row["baseline_rebatch_replacements"]
                row["physical_checks"]=checks
                return {"screened_cases":logs,"stored_edit":stored,"target":target},v
        row["physical_checks"]=checks
    return {"screened_cases":logs,"stored_edit":None,"target":None},gamma


def run(o):
    from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import RANKER,RANKER_REV
    from fit_boundary_margin_lp import candidate_report
    from verifier_cache import prepare
    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=root/"model.onnx",root/"tokenizer.json"
    for f,sha in zip((ckpt,tok),ENCODER_SHA):
        check_asset(f,sha)
    model,p,(gamma,beta)=model_info(ckpt,allow_zero=True)
    tensor,_=layer_norm_parameters(model)
    del model,p
    paths=assets(o.cache)
    prepared=prepare(*paths,o.threads,want_hidden=False)
    out={"scope":"Fitted case studies, not independent efficacy tests. In each fixed public ESCI locale pool, preselect near-boundary known Exact occasions by baseline rank and fit query ordinal only, then screen a controlled rank-500 replacement with the frozen reranker. Repeat the controlled insertion and physical search with the unmodified and edited encoders on the same isolated query batch. For the first verified win, physically change one terminal LayerNorm scale. Report out-of-scope collateral from unconditional application on the existing official test sets without selecting on those sets.",
         "model":CFG["id"],"revision":CFG["revision"],"reranker":RANKER,"reranker_revision":RANKER_REV,
         "head_known_grade_order":["Exact","Substitute","Irrelevant"],"by_locale":{}}
    for locale in ("es","jp"):
        inputs=catalogue(o,locale)
        texts,docs,labels,_,_=inputs
        case,weight=find_case(o,locale,inputs,ckpt,tok,gamma,beta,tensor,paths,prepared)
        if case["target"]:
            q=texts["test"]
            base=qat.score_ranks(forward_raw(ckpt,tok,CFG,q,o.threads),docs,127,500)
            with tempfile.TemporaryDirectory(dir=o.cache) as td:
                path=Path(td)/"patched.onnx"
                assert materialize(ckpt,path,weight,beta)==1
                edited=qat.score_ranks(forward_raw(path,tok,CFG,q,o.threads),docs,127,500)
            case["unconditional_test_collateral"]=candidate_report(qat,{"identity":base,"patch":edited},labels["test"],range(len(q)))
            case["ordered_lists_changed"]=int(np.sum(np.any(base!=edited,axis=1)))
            case["test_queries"]=len(q)
        out["by_locale"][locale]=case
        print(locale,"selected",case["target"],flush=True)
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--case-limit",type=int,default=16)
    p.add_argument("--physical-limit",type=int,default=3)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
