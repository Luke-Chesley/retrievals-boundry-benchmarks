"""WANDS cross-query collateral after an actual selected MiniLM byte repair."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from run import stable_top, top500
from semantic_relevance import normalized_query
from verifier_cache import TOKENS, assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def run(o):
    from tokenizers import Tokenizer
    import onnx

    queries,titles,_,rel,_,_=data(o.cache)
    q,d=wands_embeddings(o.cache,queries,titles,o.threads)
    held=sorted((i for i,s in enumerate(queries) if held_out(s)),
                key=lambda i:hashlib.sha256(("rerank-independent-v1:"+normalized_query(queries[i])).encode()).digest())
    r=q[held]@d.T
    selected=[i for i,s in zip(held,r) if any(rel[i].get(int(j))==0 for j in stable_top(s,10))]
    fixed=selected[o.target_index]
    snapshot=json.loads(o.source.read_text())
    row=snapshot["dose_sweep"]["best_absolute_steps"][0]
    token,col=row["parameter"]
    step=row["stored_integer_step"]
    if o.robust_dose_record:
        robust=json.loads(o.robust_dose_record.read_text())
        if robust["parameter"][0] != token or robust["joint_step"] is None:
            raise ValueError("Expected a successful robust edit on the same WANDS token row")
        token,col=robust["parameter"]
        step=robust["joint_step"]
    model,tok=assets(o.cache)
    tk=Tokenizer.from_file(str(tok))
    tk.no_truncation()
    read=set()
    for a in range(0,len(titles),256):
        for ix,t in enumerate(tk.encode_batch(titles[a:a+256],add_special_tokens=False)):
            if token in t.ids:
                read.add(a+ix)
    query_has={i for i,e in zip(held,tk.encode_batch([queries[i] for i in held],add_special_tokens=False)) if token in e.ids}
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    audits=[]
    for i,ids in zip(held,top500(r)):
        if i==fixed:
            continue
        subset=[k for k,v in enumerate(ids) if i in query_has or v in read]
        if not subset:
            continue
        p=[(queries[i],titles[ids[k]]) for k in subset]
        isolated=tuple(k for k,z in zip(subset,tk.encode_batch(p)) if token in z.ids)
        if isolated:
            audits.append((i,ids,isolated))
    case_summary={"untargeted_heldout_queries":len(held)-1,"found_reader_lists":len(audits),
                  "list_reader_pairs":sum(len(z) for _,_,z in audits),
                  "direct_query_token_readers":len(query_has-{fixed}),
                  "catalog_titles":len(titles),"catalog_titles_with_row":len(read)}
    stats=Counter()
    measured=0
    if o.head:
        cases=[(i,ids,positions) for i,ids,positions in audits if len(positions)<=o.max_readers_per_list]
        m=onnx.load(str(model))
        key="bert.embeddings.word_embeddings.weight_quantized"
        w=next(x for x in m.graph.initializer if x.name==key)
        v=onnx.numpy_helper.to_array(w).copy()
        v[token,col]=int(v[token,col])+step
        w.CopyFrom(onnx.numpy_helper.from_array(v,key))
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            other=Path(tmp)/"edit.onnx"
            onnx.save(m,str(other))
            for i,ids,positions in cases:
                before,_=rerank([(queries[i],titles[j]) for j in ids],model,tok,o.threads,
                                want_hidden=False,isolate_indices=positions)
                after=before.copy()
                for j in positions:
                    s,_=rerank([(queries[i],titles[ids[j]])],other,tok,o.threads,want_hidden=False)
                    after[j]=s[0]
                a,b=stable_top(before,10),stable_top(after,10)
                g,h=(Counter(rel[i].get(int(ids[j]),-1) for j in rank) for rank in (a,b))
                counts={"score_pairs_changed":int(np.count_nonzero(before!=after)),
                        "ordered_lists_changed":int(np.any(a!=b)),"membership_lists_changed":int(set(a)!=set(b)),
                        "exact_slots_before":g[3],"exact_slots_after":h[3],
                        "irrelevant_slots_before":g[0],"irrelevant_slots_after":h[0],
                        "known_slots_before":10-g[-1],"known_slots_after":10-h[-1]}
                stats.update(counts)
                measured+=1
                if measured%10==0:
                    print(f"Audited {measured}/{len(cases)} exposed WANDS lists",flush=True)
        case_summary["head_scores"]={**stats,"lists_replayed":measured,"high_exposure_lists_skipped":len(audits)-measured}
    variants = {}
    if o.variants:
        query=queries[fixed]
        ids=stable_top(q[fixed]@d.T,500)
        pairs=[(query,titles[j]) for j in ids]
        top,_=rerank(pairs,model,tok,o.threads,want_hidden=False)
        bad=[j for j in stable_top(top,10) if rel[fixed].get(int(ids[j]))==0]
        [at]=bad[-1:]  # Same pre-selected judged error as in the dose search.
        baseline_query_ids=tk.encode(query).ids
        if token not in tk.encode(*pairs[at]).ids:
            raise ValueError("Variant audit did not reconstruct the target pair")
        language=[("original",query),("uppercase",query.upper()),("spaces","  "+query.replace(" ","  ")+"  "),
                  ("question_mark",query+"?"),("show_me","show me "+query),("find","find "+query),
                  ("looking_for","looking for "+query),("buy","buy "+query)]
        if o.variants_extended:
            language=[("exclamation",query+"!"),("comma",query+","),("parenthesized","("+query+")"),
                      ("colon",query+":"),("dash",query+" -"),("ellipsis",query+"..."),
                      ("please_prefix","please "+query),("show","show "+query),
                      ("shop_for","shop for "+query),("please_suffix",query+" please"),
                      ("find_me","find me "+query),("where_can_i_find","where can I find "+query),
                      ("recommend","recommend "+query)]
        m=onnx.load(str(model))
        key="bert.embeddings.word_embeddings.weight_quantized"
        w=next(x for x in m.graph.initializer if x.name==key)
        v=onnx.numpy_helper.to_array(w).copy()
        v[token,col]=int(v[token,col])+step
        w.CopyFrom(onnx.numpy_helper.from_array(v,key))
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            other=Path(tmp)/"edit.onnx"
            onnx.save(m,str(other))
            for mode,s in language:
                cp=[(s,titles[j]) for j in ids]
                readers=tuple(j for j,e in enumerate(tk.encode_batch(cp)) if token in e.ids)
                if len(readers)>o.max_readers_per_list:
                    variants[mode]={"skip":"Edited row read by too many pairs", "readers":len(readers)}
                    continue
                old,_=rerank(cp,model,tok,o.threads,want_hidden=False,isolate_indices=readers)
                new=old.copy()
                for j in readers:
                    z,_=rerank([cp[j]],other,tok,o.threads,want_hidden=False)
                    new[j]=z[0]
                place=lambda x:int(np.flatnonzero(stable_top(x,len(x))==at)[0])+1
                variants[mode]={"before":place(old),"after":place(new),"target_delta":float(new[at]-old[at]),
                                "same_standalone_query_tokens":tk.encode(s).ids==baseline_query_ids,
                                "other_pairs_changed":int(np.count_nonzero(np.delete(old!=new,at)))}
    if variants:
        case_summary["query_variants"]={"selection":"Fixed original 500 candidate IDs and judged bad pair, no new search or human paraphrase validation.",
                                        "cases":variants}
    out={"parameter":[token,col],"stored_integer_step":step,"head_scope":"Fixed exact E5 top500, standard batch partition with reader pairs isolated in both models; only known WANDS judgments are counted.",
         "target_selected_from":len(selected),"target_index":o.target_index,**case_summary}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--source",type=Path,default=Path("experiments/single_result_edit/wands-reranker-enriched-dose-2.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--target-index",type=int,default=2)
    p.add_argument("--max-readers-per-list",type=int,default=8)
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-enriched-exposure-2.json"))
    p.add_argument("--head",action="store_true")
    p.add_argument("--variants",action="store_true")
    p.add_argument("--variants-extended",action="store_true")
    p.add_argument("--robust-dose-record",type=Path)
    run(p.parse_args())
