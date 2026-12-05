"""Count worthwhile swaps among verified repairs whose next entrant remains irrelevant."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from run import stable_top
from verifier_cache import TOKENS, assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def run(o):
    from tokenizers import Tokenizer

    root=Path(__file__).parent
    if o.esci:
        if o.transport or o.partial_fallback:
            raise ValueError("ESCI support is for independent preselection and physical swaps")
        from run import raw_vectors, unit
        from token_two_sided_eligibility import esci_inputs

        o.model="e5"
        cfg=json.loads(Path("models.json").read_text())["e5"]
        q,titles,d,label,groups=esci_inputs(o,cfg)
        held=sorted(groups["test"])
        folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
        qtok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        qtok.enable_truncation(max_length=128)
        qtok.enable_padding(pad_id=qtok.token_to_id("[PAD]"),pad_token="[PAD]")
        v=unit(raw_vectors(str(folder/"model.onnx"),qtok,cfg,[q[i] for i in held],o.threads))
        saved={"repair":iter(json.loads((root/"esci-reranker-batch-repair.json").read_text())["cases"])}
    else:
        saved={k:iter(json.loads((root/f"wands-reranker-batch-{k}.json").read_text())["cases"])
               for k in ("repair","pair-keyed")}
        q,titles,_,label,_,_=data(o.cache)
        allq,d=wands_embeddings(o.cache,q,titles,o.threads)
        held=[i for i,s in enumerate(q) if held_out(s)]
        v=allq[held]
    model,tok=assets(o.cache)
    tk=Tokenizer.from_file(str(tok))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    trial=None
    if o.edit:
        from reranker_wands_execute_swap import Swap
        trial=Swap(model,tok,tk,o)
    fallback=None
    if o.partial_fallback:
        if not o.edit:
            raise ValueError("Fallback requires --edit")
        fallback=iter(json.loads(o.partial_fallback.read_text())["cases"])
    last_failure=None
    if o.failed_after:
        if fallback is None:
            raise ValueError("Provide the primary and fallback replay records")
        last_failure=iter(json.loads(o.failed_after.read_text())["cases"])
    previous=None
    transfer_extra=None
    wording_locked=None
    if o.transfer_refits:
        if not o.transport or o.wording_control:
            raise ValueError("Refit transport requires an alternate BGE candidate list")
        wording_locked=iter(json.loads(o.transfer_refits.read_text())["cases"])
    if o.transport_fallback:
        if not o.transport:
            raise ValueError("Provide the primary transport recipe too")
        transfer_extra=iter(json.loads(o.transport_fallback.read_text())["cases"])
    if o.transport:
        from reranker_wands_execute_swap import transport

        previous=iter(json.loads(o.transport.read_text())["cases"])
        if not o.wording_control:
            from benchmark import encode
            from model_crossover import setup

            o.model,o.dataset="bge","wands"
            cfg=json.loads(Path("models.json").read_text())["bge"]
            _,bge_docs,_,_=setup(o,cfg)
            bge_query=encode(o.cache,o.model,cfg,q,True,64,o.threads,64,"wands-quality-swap-transport")
    cases=[]
    totals=Counter()
    refitter=None
    for i,s in zip(held,v@d.T):
        order=stable_top(s,500)
        if not any(label[i].get(int(j))==0 for j in order[:10]):
            continue
        pairs=[(q[i],titles[j]) for j in order]
        scores,_=rerank(pairs,model,tok,o.threads,want_hidden=False)
        h=stable_top(scores,11)
        bad=[int(j) for j in h[:10] if label[i].get(int(order[j]))==0]
        if not bad or float(scores[bad[-1]]-scores[h[10]])>.30:
            continue
        at=bad[-1]
        tokens=[set(item.ids) for item in tk.encode_batch(pairs)]
        item_only=tokens[at]-set(tk.encode(q[i]).ids)
        if not item_only:
            continue
        other=set().union(*(row for j,row in enumerate(tokens) if j!=at))
        unique=bool(item_only-other)
        mode="repair" if unique else "pair-keyed"
        if mode not in saved:
            continue
        rec=next(saved[mode])
        assert rec["original_rank"]==int(np.flatnonzero(h==at)[0])+1
        successful=[r for r in rec["physical"] if r["after"]>10 and r["other_scores_changed"]==0]
        if not successful:
            continue
        totals["previous_physical_repairs"]+=1
        if unique:
            base,_=rerank(pairs,model,tok,o.threads,want_hidden=False,isolate_indices=(at,))
        else:
            base=scores
        rank=stable_top(base,500)
        y=label[i]
        if y.get(int(order[rank[10]]))!=0:
            continue
        totals["untouched_replacement_is_irrelevant"]+=1
        result={"protocol":"exclusive" if unique else "pair_keyed","closest_known_exact":None,
                "closest_known_partial":None}
        options={}
        for grade,k in ((3,"exact"),(2,"partial")):
            for j,p in enumerate(rank[11:],12):
                if y.get(int(order[p]))!=grade:
                    continue
                delta=float(base[rank[10]]-base[p])
                options[k]=int(p)
                result["closest_known_"+k]={"baseline_rank":j,"required_margin":delta}
                totals["with_known_"+k+"_in_top500"]+=1
                if j<=100:
                    totals["with_known_"+k+"_in_top100"]+=1
                break
        skipped_fallback=False
        if fallback is not None:
            pre=next(fallback)
            physical=pre["joint_replay"]["physical"]
            if any(v["positive_rank"]<=10<v["negative_rank"] and v["other_scores_changed"]==0 for v in physical):
                skipped_fallback=True
                result["fallback_skip"]="Primary recipe already succeeds"
            elif "partial" not in options:
                skipped_fallback=True
                result["fallback_skip"]="No judged Partial to promote"
        if last_failure is not None:
            prev=next(last_failure).get("joint_replay",{}).get("physical",[])
            if any(v["positive_rank"]<=10<v["negative_rank"] and v["other_scores_changed"]==0 for v in prev):
                skipped_fallback=True
                result["fallback_skip"]="Partial fallback already succeeds with one promotion byte"
        if trial is not None and options and not skipped_fallback:
            k="partial" if fallback is not None else ("exact" if "exact" in options else "partial")
            target=options[k]
            result["joint_replay"]=trial.evaluate(pairs,base,at,target,successful[0],
                                                   [y.get(int(j),-1) for j in order],rank,tokens)
            totals["new_promotion_attempts"]+=1
            p=result["joint_replay"]["physical"]
            good=next((x for x in p if x["positive_rank"]<=10<x["negative_rank"] and x["other_scores_changed"]==0),None)
            if good:
                totals["successful_quality_swaps"]+=1
                totals["successful_"+k+"_swaps"]+=1
            print(f"Known replacements tested: {totals['new_promotion_attempts']}",flush=True)
        if previous is not None:
            selected=next(previous)
            proof=selected.get("joint_replay",{})
            success=next((p for p in proof.get("physical",[]) if p["positive_rank"]<=10<p["negative_rank"] and p["other_scores_changed"]==0),None)
            if transfer_extra is not None:
                extra=next(transfer_extra)
                if success is None:
                    proof=extra.get("joint_replay",{})
                    success=next((p for p in proof.get("physical",[]) if p["positive_rank"]<=10<p["negative_rank"] and p["other_scores_changed"]==0),None)
            refitted=next(wording_locked).get("wording_refit",{}) if wording_locked is not None else None
            if success is not None:
                totals["fixed_successful_e5_recipes"]+=1
                positive=options["exact"] if proof["promoted_grade"]==3 else options["partial"]
                if o.wording_refit is not None or o.wording_refit_all:
                    if o.wording_refit_all or len(cases)==o.wording_refit:
                        from reranker_wands_execute_swap import Swap
                        from reranker_wands_wording_refit import refit

                        if refitter is None:
                            refitter=Swap(model,tok,tk,o)
                        result["wording_refit"]=refit(refitter,pairs,[at,positive],
                                                       [proof["demotion_byte"],success["promotion_byte"]])
                        totals["wording_refits"]+=1
                        print(f"Completed {totals['wording_refits']} fixed-coordinate wording grids",flush=True)
                    cases.append(result)
                    continue
                if o.wording_control:
                    result["wording_control"]={}
                    base_query=q[i]
                    variants={"as_typed":base_query,"uppercase":base_query.upper(),
                              "question_mark":base_query+"?","show_me":"show me "+base_query,
                              "exclamation":base_query+"!"}
                    for name,variant in variants.items():
                        counterfactual=transport(model,tok,o,[(variant,titles[j]) for j in order],
                                                 [at,positive],[proof["demotion_byte"],success["promotion_byte"]],
                                                 [y.get(int(j),-1) for j in order])
                        result["wording_control"][name]=counterfactual
                        a,b=counterfactual["negative_positive_ranks_before"]
                        aa,bb=counterfactual["negative_positive_ranks_after"]
                        totals[name+"_cases"]+=1
                        if a<=10<b:
                            totals[name+"_baseline_errors"]+=1
                            if aa>10>=bb:
                                totals[name+"_baseline_errors_repaired"]+=1
                        if a>10>=b and not aa>10>=bb:
                            totals[name+"_target_state_regressions"]+=1
                    cases.append(result)
                    continue
                retriever_score=bge_query[i]@bge_docs.T
                ranked=stable_top(retriever_score,500)
                positions={int(x):j for j,x in enumerate(ranked)}
                if refitted is not None:
                    if not refitted.get("selected_bytes"):
                        cases.append(result)
                        continue
                    totals["refitted_e5_swaps"]+=1
                    neg_id,pos_id=int(order[at]),int(order[positive])
                    if neg_id not in positions or pos_id not in positions:
                        result["refit_bge_comparison"]={"skip":"One known item is absent from the fixed BGE candidate list"}
                        cases.append(result)
                        continue
                    totals["refits_with_both_items_on_bge"]+=1
                    audit={}
                    for name,variant in {"original":q[i],"question_mark":q[i]+"?",
                                         "exclamation":q[i]+"!","show_me":"show me "+q[i]}.items():
                        p=[(variant,titles[j]) for j in ranked]
                        z=[positions[neg_id],positions[pos_id]]
                        audit[name]={}
                        for kind,patch in (("locked",refitted["original_bytes"]),("refit",refitted["selected_bytes"])):
                            stat=transport(model,tok,o,p,z,patch,[y.get(int(j),-1) for j in ranked])
                            audit[name][kind]=stat
                            old=stat["negative_positive_ranks_before"]
                            new=stat["negative_positive_ranks_after"]
                            if old[0]<=10<old[1]:
                                totals[f"{name}_{kind}_baseline_errors"]+=1
                                if new[0]>10>=new[1]:
                                    totals[f"{name}_{kind}_repaired"]+=1
                            totals[f"{name}_{kind}_goal"]+=int(new[0]>10>=new[1])
                    result["refit_bge_comparison"]=audit
                    cases.append(result)
                    continue
                if int(order[at]) not in positions or int(order[positive]) not in positions:
                    result["transport"]={"skip":"One or both known targets are missing from BGE top 500"}
                    if o.allow_known_admission:
                        full_order=stable_top(retriever_score,len(retriever_score))
                        result["transport"]["negative_positive_bge_retrieval_ranks"]=[
                            int(np.flatnonzero(full_order==int(order[x]))[0])+1 for x in (at,positive)]
                        if int(order[at]) in positions and int(order[positive]) not in positions:
                            # This is an injection control, not an edited BGE model.
                            if positions[int(order[at])]==499:
                                ranked=np.concatenate((ranked[:498],ranked[499:],[order[positive]]))
                            else:
                                ranked=np.concatenate((ranked[:499],[order[positive]]))
                            pmap={int(x):j for j,x in enumerate(ranked)}
                            result["transport"]["known_admission_control"]=transport(
                                model,tok,o,[(q[i],titles[j]) for j in ranked],
                                [pmap[int(order[at])],pmap[int(order[positive])]],
                                [proof["demotion_byte"],success["promotion_byte"]],
                                [y.get(int(j),-1) for j in ranked])
                            totals["known_admission_controls"]+=1
                        elif int(order[at]) not in positions and int(order[positive]) in positions:
                            one=transport(model,tok,o,[(q[i],titles[j]) for j in ranked],
                                          [positions[int(order[positive])]],
                                          [proof["demotion_byte"],success["promotion_byte"]],
                                          [y.get(int(j),-1) for j in ranked])
                            result["transport"]["positive_only_control"]={
                                "rank_before":one["negative_positive_ranks_before"][0],
                                "rank_after":one["negative_positive_ranks_after"][0],
                                "other_scores_changed":one["other_scores_changed"]}
                            totals["bad_item_already_excluded_by_first_stage"]+=1
                else:
                    totals["both_items_on_bge_list"]+=1
                    baseline_and_edit=transport(model,tok,o,[(q[i],titles[j]) for j in ranked],
                                                [positions[int(order[at])],positions[int(order[positive])]],
                                                [proof["demotion_byte"],success["promotion_byte"]],
                                                [y.get(int(j),-1) for j in ranked])
                    result["transport"]=baseline_and_edit
                    a,b=baseline_and_edit["negative_positive_ranks_before"]
                    aa,bb=baseline_and_edit["negative_positive_ranks_after"]
                    if a<=10<b:
                        totals["same_error_present_on_bge"]+=1
                        if aa>10>=bb:
                            totals["same_error_repaired_on_bge"]+=1
                    if aa>10>=bb:
                        totals["achieved_target_state_after_edit_on_bge"]+=1
        cases.append(result)
    assert all(next(it,None) is None for it in saved.values())
    if previous is not None:
        assert next(previous,None) is None
    if fallback is not None:
        assert next(fallback,None) is None
    if transfer_extra is not None:
        assert next(transfer_extra,None) is None
    if last_failure is not None:
        assert next(last_failure,None) is None
    if wording_locked is not None:
        assert next(wording_locked,None) is None
    out={"totals":dict(totals),"cases":cases,
         "scope":"Opportunity only, no new weights. Replay each previous eligibility rule. When its unedited matched #11 is judged Irrelevant, identify the nearest judged Exact and Partial outside the head and the score gain needed to outrank #11 after the original error is demoted. Unjudged candidates are not assigned labels."}
    if o.edit:
        out["scope"]="Same nine verified WANDS near-cutoff demotions with an irrelevant baseline replacement. Choose closest judged Exact if present, otherwise closest judged Partial. Compose first successful negative byte with a screened positive byte. Apply physically measured singleton deltas only on the two selected pairs, leaving other scores fixed."
    if previous is not None:
        out["scope"]="Evaluate locked E5/MiniLM successful two-byte recipes again under BGE exact top-500 candidate lists. Same WANDS query and target products. No refit, exact-pair score routing, same MiniLM checkpoint."
        if o.wording_control:
            out["scope"]="Evaluate locked successful E5/MiniLM two-byte recipes on predeclared typography and wrapping changes, keeping original E5 candidates and ordinary matched batched baseline fixed per variant. No refit, exact-pair score routing, no new human labels."
        if o.wording_refit_all:
            from reranker_wands_wording_refit import summarize

            out["grid_summary"]=summarize(cases)
            out["scope"]="Apply the same exhaustive two-coordinate dose grid to all seven prior successful WANDS pair swaps. Fit original plus question mark, then physically evaluate unused wordings. No new human labels."
        elif o.wording_refit is not None:
            out["scope"]=f"Retrospective wording pilot on WANDS quality-swap case {o.wording_refit}: keep two nominated coordinates fixed, refit both bytes to the original and question-mark versions, then physically check the unused wordings. No new human labels."
    if wording_locked is not None:
        out["scope"]="Locked single-wording and E5-fitted two-wording doses compared on BGE candidates for the same product pairs. Same MiniLM reranker, fixed candidate IDs per query, no fitting on BGE or fresh human labels."
    if o.esci:
        out["scope"]=out["scope"].replace("Same nine verified WANDS","Verified held-out ESCI isolated-row").replace("WANDS","held-out ESCI").replace("with an irrelevant baseline replacement","with an irrelevant baseline replacement")
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-swap-opportunity.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--edit",action="store_true")
    p.add_argument("--esci",action="store_true")
    p.add_argument("--transport",type=Path)
    p.add_argument("--wording-control",action="store_true")
    p.add_argument("--wording-refit",type=int)
    p.add_argument("--wording-refit-all",action="store_true")
    p.add_argument("--transport-fallback",type=Path)
    p.add_argument("--transfer-refits",type=Path)
    p.add_argument("--allow-known-admission",action="store_true")
    p.add_argument("--partial-fallback",type=Path)
    p.add_argument("--failed-after",type=Path)
    p.add_argument("--promotion-beam",action="store_true")
    run(p.parse_args())
