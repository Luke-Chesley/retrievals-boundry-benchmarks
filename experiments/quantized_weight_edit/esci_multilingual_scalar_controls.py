"""Physical same-dose sign and int8 locality control on locked one-scalar case studies."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG,MODEL,ENCODER_SHA,catalogue,check_asset,assets,qat,
    forward_raw,model_info,materialize,layer_norm_parameters,
)
from experiments.quantized_weight_edit.esci_multilingual_scalar_case import (
    head, grade_counts, slate_scores, classify, targets,
)


def codes(x):
    step=np.maximum(np.max(np.abs(x),axis=1),1e-9)/127
    return step,np.rint(x/step[:,None]).astype(np.int16)


def locality(before,after,axis):
    s0,a=codes(before)
    s1,b=codes(after)
    outside=np.arange(a.shape[1])!=axis
    return {"row_steps_changed":int(np.count_nonzero(s0!=s1)),
            "focal_code_changed_rows":int(np.count_nonzero(a[:,axis]!=b[:,axis])),
            "other_codes_changed_rows":int(np.sum(np.any(a[:,outside]!=b[:,outside],axis=1))),
            "other_raw_dimensions_changed_rows":int(np.sum(np.any(before[:,outside]!=after[:,outside],axis=1)))}


def activation_collateral(before,after,axis,baseline,patch):
    """Summarize the actual focal raw response, not an inferred query label."""
    move=np.abs(after[:,axis].astype(float)-before[:,axis])
    _,a=codes(before)
    _,b=codes(after)
    order=np.argsort(move,kind="stable")
    counts=np.asarray([500-len(set(x)&set(y)) for x,y in zip(baseline,patch)])
    return [{"queries":len(ix),"raw_abs_delta_range":[float(move[ix].min()),float(move[ix].max())],
             "focal_code_moves":int(np.count_nonzero(a[ix,axis]!=b[ix,axis])),
             "memberships_changed":int(np.count_nonzero(counts[ix])),
             "candidate_replacements":int(counts[ix].sum())}
            for ix in np.array_split(order,4) if len(ix)]


def run(o):
    from fit_boundary_margin_lp import candidate_report
    from verifier_cache import prepare, run as rerank
    record=json.loads(o.locked.read_text())
    if record["model"]!=CFG["id"] or record["revision"]!=CFG["revision"]:
        raise ValueError("Expected the exact multilingual scalar report")
    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=root/"model.onnx",root/"tokenizer.json"
    for f,sha in zip((ckpt,tok),ENCODER_SHA):
        check_asset(f,sha)
    model,p,(gamma,beta)=model_info(ckpt,allow_zero=True)
    tensor,_=layer_norm_parameters(model)
    del model,p
    paths=assets(o.cache)
    prepared=prepare(*paths,o.threads,want_hidden=False)
    report={"scope":"Locked fit cases, no new fitting. Physically apply the stored sign or its reverse and compare the same isolated fit query, same frozen title index and one score union. Out-of-scope behavior on the existing test locale is diagnostic only. Compare raw output components and symmetric int8 document-search query codes before and after.",
            "locked_report":o.locked.name,"all_proposals_shared_union_and_isolated_pairs":o.all_proposals,"by_locale":{}}
    for locale,case in record["by_locale"].items():
        edit=case["stored_edit"]
        if edit is None:
            report["by_locale"][locale]={"status":"no locked fit case"}
            continue
        if edit["tensor"]!=tensor:
            raise ValueError("Wrong stored LayerNorm scale")
        j,delta=edit["coordinate"],edit["stored_delta"]
        q,docs,truth,_,titles=catalogue(o,locale)
        target=case["target"]
        i=target["fit_query_ordinal"]-1
        base_fit=forward_raw(ckpt,tok,CFG,q["fit"],o.threads)
        ranked=qat.score_ranks(base_fit,docs,127,560)
        pos,qi,item=targets(ranked,truth["fit"])[target["fit_case_order"]-1]
        if pos!=target["fit_batch_retrieval_rank"] or qi!=i:
            raise ValueError("Fit target did not reproduce")
        selected_query=[q["fit"][i]]
        same_raw=forward_raw(ckpt,tok,CFG,selected_query,o.threads)
        same=qat.score_ranks(same_raw,docs,127,560)[0]
        baseline_fit=same[:500]
        if same.tolist().index(item)+1!=target["before_retrieval_rank"]:
            raise ValueError("The isolated unmodified case did not reproduce")
        baseline=forward_raw(ckpt,tok,CFG,q["test"],o.threads)
        base=qat.score_ranks(baseline,docs,127,500)
        test_states={"identity":base}
        fit_states={"identity":baseline_fit}
        fit_vectors={"identity":same_raw}
        arms={}
        arm_values={"locked":(j,delta),"sign_reverse":(j,-delta)}
        if o.all_proposals:
            for proposal in case["screened_cases"][target["fit_case_order"]-1]["physical_checks"]:
                if (proposal["coordinate"],proposal["stored_delta"])!=(j,delta):
                    arm_values[f"fitted_alternative_{proposal['coordinate']}"]=(proposal["coordinate"],proposal["stored_delta"])
        with tempfile.TemporaryDirectory(dir=o.cache) as td:
            path=Path(td)/"physical.onnx"
            for name,(axis,dose) in arm_values.items():
                v=gamma.copy()
                v[axis]+=np.float32(dose)
                assert materialize(ckpt,path,v,beta)==1
                rex=forward_raw(path,tok,CFG,selected_query,o.threads)
                fit_vectors[name]=rex
                fit_states[name]=qat.score_ranks(rex,docs,127,500)[0]
                if name.startswith("fitted_alternative_"):
                    arms[name]={"stored_delta":float(v[axis]-gamma[axis]),"coordinate":axis}
                    continue
                tx=forward_raw(path,tok,CFG,q["test"],o.threads)
                test_states[name]=qat.score_ranks(tx,docs,127,500)
                arms[name]={"stored_delta":float(v[j]-gamma[j]),"held_out_quantization":locality(baseline,tx,j),
                            "held_out_focal_activation_quartiles":activation_collateral(baseline,tx,j,base,test_states[name])}
        scores=slate_scores(selected_query[0],titles,fit_states.values(),paths,o.threads,prepared)
        for name,r in fit_states.items():
            h=head(r,scores)
            direction=qat.unit(qat.round_rows(fit_vectors[name],127))[0]
            margin=direction@(docs[item]-docs[int(baseline_fit[-1])])
            arms.setdefault(name,{})["target_query"]={
                "score_margin_against_original_rank500":float(margin),
                "target_candidate_rank":r.tolist().index(item)+1 if item in r else None,
                "target_rerank_rank":h.index(item)+1 if item in h else None,
                "head_exact_substitute_irrelevant":grade_counts(h,truth["fit"][i]),
                "candidate_changes":classify(truth["fit"][i],baseline_fit,r)}
        if o.all_proposals:
            ids=sorted({int(d) for rank in fit_states.values() for d in rank})
            pairs=[(selected_query[0],titles[d]) for d in ids]
            scores_one,_=rerank(pairs,*paths,o.threads,want_hidden=False,prepared=prepared,
                                isolate_indices=range(len(pairs)))
            solo=dict(zip(ids,map(float,scores_one)))
            for name,rank in fit_states.items():
                h=head(rank,solo)
                arms[name]["isolated_pair_rerank"]={"target_rerank_rank":h.index(item)+1 if item in h else None,
                                        "head_exact_substitute_irrelevant":grade_counts(h,truth["fit"][i])}
        if arms["locked"]["target_query"]["target_candidate_rank"]!=target["after_retrieval_rank"]:
            raise ValueError("Locked edited case did not reproduce")
        cand=candidate_report(qat,test_states,truth["test"],range(len(base)))
        if cand["by_arm"]["locked"]!=case["unconditional_test_collateral"]["by_arm"]["patch"]:
            raise ValueError("Held-out locked physical candidate metrics disagree")
        report["by_locale"][locale]={"coordinate":j,"arms":arms,"candidate_metrics":cand}
        print(locale,arms["locked"],arms["sign_reverse"],flush=True)
    o.out.write_text(json.dumps(report,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--locked",type=Path,required=True)
    p.add_argument("--all-proposals",action="store_true",help="Include the held-in physical alternatives and isolate cross-encoder pairs")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
