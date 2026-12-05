"""Run a downstream-selected ESCI repair against a frozen IVF candidate index."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from approximate_index_replay import query_ivf
from run import rank, raw_vectors, stable_top, unit
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank

BGE_RERANKER_ID="Xenova/bge-reranker-base"
BGE_RERANKER_REV="cbd4c47f870c4bb77534e06b8853de9c6e958b82"


def reranker_assets(cache, name):
    if name=="minilm":
        return assets(cache)
    if name!="bge":
        raise ValueError(f"Unrecognized cross-encoder: {name}")
    from benchmark import download
    folder=cache/"models"/f"ce-bge-{BGE_RERANKER_REV[:8]}"
    url=f"https://huggingface.co/{BGE_RERANKER_ID}/resolve/{BGE_RERANKER_REV}/"
    model,tok=folder/"ranker.onnx",folder/"tokenizer.json"
    download(url+"onnx/model_quantized.onnx",model)
    download(url+"tokenizer.json",tok)
    return model,tok


def run(o):
    import onnx
    from tokenizers import Tokenizer

    selected=json.loads(o.admission.read_text())
    if selected.get("retriever","e5")!=o.model:
        raise ValueError("Admission evidence does not match the requested retriever")
    cfg=json.loads(Path("models.json").read_text())[o.model]
    q,titles,d,truth,groups=esci_inputs(o,cfg)
    folder=o.cache/"models"/(o.model+"-"+cfg["revision"][:8])
    enc=folder/"model.onnx"
    tk=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    subset=sorted(groups["test"])
    vec=unit(raw_vectors(str(enc),tk,cfg,[q[j] for j in subset],o.threads))
    records=iter(selected["cases"])
    recovered=[]
    for i,v,s in zip(subset,vec,vec@d.T):
        order=stable_top(s,2000)
        misses=sum(truth[i].get(int(j))==3 for j in order[500:])
        if misses:
            a=next(records)
            assert a["number_of_judged_exact_misses"]==misses
            recovered.extend((k["retrieval_rank"],i,v,int(order[k["retrieval_rank"]-1]))
                             for k in a["head_opportunities"] if k["net_known_exact"]>0 or k["net_known_irrelevant"]<0)
    assert next(records,None) is None
    [(_,i,base,item)]=[r for r in recovered if o.target_rank is None or r[0]==o.target_rank]
    sibling_items={rr:j for rr,qi,_,j in recovered if qi==i}
    y=truth[i]
    cross=getattr(o,"reranker","minilm")
    ce,tok=reranker_assets(o.cache,cross)
    train=np.random.default_rng(o.seed).choice(len(d),min(8000,len(d)),replace=False)
    centers=unit(MiniBatchKMeans(n_clusters=64,batch_size=768,max_iter=15,n_init=1,random_state=o.seed)
                 .fit(d[train]).cluster_centers_)
    assignments=np.argmax(d@centers.T,axis=1)
    out={"scope":"One previously selected judged Exact whose counterfactual admission improved the frozen MiniLM head. Frozen sampled catalog and IVF cells; only the query-side stored edit is applied. Match reranker scores by union within each probe setting.","variants":{}}
    exact=stable_top(base@d.T,500)
    exact_sets={"baseline":exact}
    for path in o.recipes:
        recipe=json.loads(path.read_text())
        if recipe.get("model","e5")!=o.model:
            raise ValueError("Physical recipe does not match the requested retriever")
        chosen_rank=o.target_rank if o.recipe_rank is None else o.recipe_rank
        if chosen_rank is not None and chosen_rank not in sibling_items:
            raise ValueError("The selected recipe rank is not a known target on this query")
        proof=[r for t in recipe["targets"] if chosen_rank is None or t["rank_before"]==chosen_rank
               for r in t["physical"]]
        if not proof:
            continue
        [r]=proof
        a,b=r["token_row_and_coordinate"]
        m=onnx.load(str(enc))
        w=next(p for p in m.graph.initializer if p.name==WORD)
        arr=onnx.numpy_helper.to_array(w).copy()
        arr[a,b]+=np.float32(r["stored_delta"])
        if "additional_stored_edit" in r:
            add=r["additional_stored_edit"]
            row,col=add["token_row_and_coordinate"]
            if row!=a:
                raise ValueError("Matched title-reader reindex expects both edits to share a token row")
            arr[row,col]+=np.float32(add["stored_delta"])
        w.CopyFrom(onnx.numpy_helper.from_array(arr,WORD))
        x=unit(raw_vectors(m.SerializeToString(),tk,cfg,[q[i]],o.threads))[0]
        modes={}
        edited_exact=stable_top(x@d.T,500)
        exact_sets[path.name]=edited_exact
        for p in (o.probes or (2,4,8,16,32,48,64)):
            raw=list(map(int,query_ivf(base,d,centers,assignments,p)[-1]))
            changed=list(map(int,query_ivf(x,d,centers,assignments,p)[-1]))
            admitted=raw if item in raw else raw[:-1]+[item]
            union=list(dict.fromkeys(raw+changed+admitted))
            logits,_=rerank([(q[i],titles[j]) for j in union],ce,tok,o.threads,want_hidden=False)
            lookup=dict(zip(union,map(float,logits)))
            def stats(ids):
                rr=sorted(ids,key=lambda j:-lookup[j])
                return {"contains_target":item in ids,"target_rerank":rr.index(item)+1 if item in rr else None,
                        "known_exact_top10":sum(y.get(j)==3 for j in rr[:10])}
            modes[str(p)]={"baseline":stats(raw),"edited":stats(changed),"explicit_admission_control":stats(admitted),
                           "baseline_exact_overlap":len(set(raw)&set(exact))/500,
                           "edited_exact_overlap":len(set(changed)&set(edited_exact))/500}
        out["variants"][path.name]={"exact_baseline_rank":rank(base@d.T,item),"exact_patched_rank":rank(x@d.T,item),
                                   "probe_counts":modes}
        if o.siblings:
            union=list(dict.fromkeys([*map(int,exact),*map(int,edited_exact)]))
            logits,_=rerank([(q[i],titles[j]) for j in union],ce,tok,o.threads,want_hidden=False)
            by_doc=dict(zip(union,map(float,logits)))
            orders=[sorted(map(int,inds),key=lambda j:-by_doc[j]) for inds in (exact,edited_exact)]
            out["variants"][path.name]["same_query_head"]={
                "known_exact_top10":[sum(y.get(j)==3 for j in result[:10]) for result in orders],
                "stable_rerank_positions_by_original_rank":{
                    str(k):[r.index(j)+1 if j in r else None for r in orders] for k,j in sibling_items.items()},
                "exact_retrieval_positions_by_original_rank":{
                    str(k):[rank(base@d.T,j),rank(x@d.T,j)] for k,j in sibling_items.items()}}
            out["variants"][path.name]["selected_recipe_rank"]=chosen_rank
        if o.wording:
            texts={"original":q[i],"question-mark":q[i]+"?","uppercase":q[i].upper(),
                   "show-me":"show me "+q[i],"looking-for":"looking for "+q[i],"please":q[i]+" please"}
            v0=unit(raw_vectors(str(enc),tk,cfg,list(texts.values()),o.threads))
            v1=unit(raw_vectors(m.SerializeToString(),tk,cfg,list(texts.values()),o.threads))
            wording={}
            for tag,qt,a,b in zip(texts,texts.values(),v0,v1):
                scores0,scores1=a@d.T,b@d.T
                sets=[stable_top(xs,500) for xs in (scores0,scores1)]
                ids=list(dict.fromkeys(int(j) for inds in sets for j in inds))
                logits,_=rerank([(qt,titles[j]) for j in ids],ce,tok,o.threads,want_hidden=False)
                fixed=dict(zip(ids,map(float,logits)))
                orders=[sorted(map(int,inds),key=lambda j:-fixed[j]) for inds in sets]
                wording[tag]={"exact_ranks":[rank(scores0,item),rank(scores1,item)],
                              "rerank_positions":[o.index(item)+1 if item in o else None for o in orders],
                              "known_exact_top10":[sum(y.get(j)==3 for j in o[:10]) for o in orders]}
            out["variants"][path.name]["heldout_wording_stress"]=wording
        if o.reindex:
            reads=[]
            for start in range(0,len(titles),256):
                for j,batch in enumerate(tk.encode_batch([cfg["doc_prefix"]+t for t in titles[start:start+256]])):
                    if a in batch.ids:
                        reads.append(start+j)
            original_d=d.copy()
            patched_d=d.copy()
            if reads:
                texts=[titles[j] for j in reads]
                do={**cfg,"query_prefix":cfg["doc_prefix"]}
                original_d[reads]=unit(raw_vectors(str(enc),tk,do,texts,o.threads))
                patched_d[reads]=unit(raw_vectors(m.SerializeToString(),tk,do,texts,o.threads))
            candidates=[stable_top(u@v.T,500) for u,v in ((base,original_d),(x,original_d),(x,patched_d))]
            union=list(dict.fromkeys(int(j) for order in candidates for j in order))
            logits,_=rerank([(q[i],titles[j]) for j in union],ce,tok,o.threads,want_hidden=False)
            fixed=dict(zip(union,map(float,logits)))
            top=[sorted(map(int,ids),key=lambda j:-fixed[j]) for ids in candidates]
            scores0=vec@original_d.T
            scores1=vec@patched_d.T
            orders0=[stable_top(row,500) for row in scores0]
            orders1=[stable_top(row,500) for row in scores1]
            off_target=[ix for ix,qi in enumerate(subset) if qi!=i]
            reindex_swaps=[500-len(set(orders0[ix])&set(orders1[ix])) for ix in off_target]
            out["variants"][path.name]["matched_reader_reindex"]={
                "titles_reading_row":len(reads),
                "full_exact_ranks":[rank(u@v.T,item) for u,v in ((base,original_d),(x,original_d),(x,patched_d))],
                "rank_contexts":["original","query_only","query_plus_reencoded_title_readers"],
                "target_reranked_positions":[r.index(item)+1 if item in r else None for r in top],
                "known_exact_top10":[sum(y.get(j)==3 for j in r[:10]) for r in top],
                "test_query_rows_with_document_side_score_changes":int(np.any(scores0!=scores1,axis=1).sum()),
                "other_test_queries":len(off_target),
                "other_test_queries_with_document_side_top500_set_changes":sum(k>0 for k in reindex_swaps),
                "other_test_queries_with_document_side_top10_order_changes":sum(not np.array_equal(orders0[ix][:10],orders1[ix][:10]) for ix in off_target),
                "total_document_side_replacements_over_other_test_queries":sum(reindex_swaps)}
    if o.shared_exact:
        if getattr(o,"explicit_siblings",False):
            novel={r:j for r,j in sibling_items.items() if j not in exact}
            for r,j in novel.items():
                exact_sets[f"explicit-admission-{r}"]=np.r_[exact[:-1],j]
            if len(novel)>1:
                exact_sets["explicit-admission-all"]=np.r_[exact[:-len(novel)],list(novel.values())]
        ids=sorted({int(j) for inds in exact_sets.values() for j in inds})
        logits,_=rerank([(q[i],titles[j]) for j in ids],ce,tok,o.threads,want_hidden=False,
                        isolate_indices=range(len(ids)) if o.singleton_scorer else ())
        by_doc=dict(zip(ids,map(float,logits)))
        states={}
        for name,order in exact_sets.items():
            served=sorted(map(int,order),key=lambda j:-by_doc[j])
            head=served[:10]
            states[name]={"known_exact_top10":sum(y.get(j)==3 for j in head),
                          "known_irrelevant_top10":sum(y.get(j)==0 for j in head),
                          "target_rerank":served.index(item)+1 if item in served else None,
                          "candidate_replacements":500-len(set(order)&set(exact))}
            if o.siblings:
                states[name]["rerank_positions_by_original_rank"]={
                    str(r):served.index(j)+1 if j in served else None for r,j in sibling_items.items()}
        out["shared_exact_reranker"]={"scored_union":len(ids),"states":states,
                                      "batch_policy":"one pair per inference" if o.singleton_scorer else "standard length-sorted batches"}
    if cross!="minilm":
        out["reranker"]={"model":BGE_RERANKER_ID,"revision":BGE_RERANKER_REV}
        out["scope"]=out["scope"].replace("the frozen MiniLM head","the reference MiniLM head")+" Replayed with the pinned alternate cross-encoder."
    if o.model != "e5":
        out["retriever"]=o.model
    if o.target_rank is not None:
        out["selected_baseline_rank"]=o.target_rank
    if o.seed != 971:
        out["index_seed"]=o.seed
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    root=Path("experiments/single_result_edit")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--admission",type=Path,default=root/"esci-reranker-wide-admission.json")
    p.add_argument("--out",type=Path,default=root/"esci-downstream-selected-ann.json")
    p.add_argument("--recipes",type=Path,nargs="+",required=True)
    p.add_argument("--reindex",action="store_true")
    p.add_argument("--wording",action="store_true",help="Audit locked edit on five simple unseen query wrappers; labels inherited from original.")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=971)
    p.add_argument("--model",choices=("e5","bge","minilm"),default="e5")
    p.add_argument("--reranker",choices=("minilm","bge"),default="minilm")
    p.add_argument("--target-rank",type=int,help="Select a unique oracle candidate by its original rank.")
    p.add_argument("--recipe-rank",type=int,help="Within that same query, apply the recipe fitted to this sibling rank.")
    p.add_argument("--siblings",action="store_true",help="Record exact retrieval and cross-encoder changes for all known same-query opportunities.")
    p.add_argument("--shared-exact",action="store_true",help="Evaluate every exact candidate list using a single reranker score map.")
    p.add_argument("--explicit-siblings",action="store_true",help="Include one-item and all-siblings tail-replacement controls in the shared exact replay.")
    p.add_argument("--singleton-scorer",action="store_true",help="Use context-independent one-pair reranker inference for the common exact score map.")
    p.add_argument("--probes",type=int,choices=range(1,65),nargs="+")
    run(p.parse_args())
