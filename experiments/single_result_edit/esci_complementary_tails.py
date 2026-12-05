"""Select fixed-size tail swaps from complementary scores, without labels at inference."""
import argparse
import hashlib
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from run import raw_vectors, stable_top, unit
from token_two_sided_eligibility import esci_inputs


def orders(scores, k):
    return np.stack([stable_top(row,k) for row in scores])


def policies(q, base, other, mode, pool, primary_limit, swap, rank_boost):
    original=base[q,:500].tolist()
    present=set(original)
    short={int(j):pos for pos,j in enumerate(base[q,:primary_limit],1)}
    if mode=="alternate":
        picks=[int(j) for j in other[q,:pool] if int(j) not in present and int(j) in short]
    else:
        ranked=[(1/(60+k)+rank_boost/(60+short[int(j)]),k,int(j))
                for k,j in enumerate(other[q,:pool],1) if int(j) not in present and int(j) in short]
        picks=[j for _,_,j in sorted(ranked,key=lambda t:(-t[0],t[1]))]
    return original, picks[:swap]


def evaluate(ids, base, other, truth, params):
    counts=Counter({k:0 for k in ("queries","changed_queries","candidates_replaced","known_exact_admitted",
                                  "known_exact_evicted","known_irrelevant_admitted","known_irrelevant_evicted",
                                  "queries_with_known_exact_gain","queries_with_known_exact_loss")})
    for q in ids:
        old,picks=policies(q,base,other,*params)
        labels=truth[q]
        counts["queries"]+=1
        if not picks:
            continue
        drop=old[-len(picks):]
        counts["changed_queries"]+=1
        counts["candidates_replaced"]+=len(picks)
        gains=[sum(labels.get(j)==grade for j in picks) for grade in (3,0)]
        losses=[sum(labels.get(j)==grade for j in drop) for grade in (3,0)]
        for ix,name in enumerate(("exact","irrelevant")):
            counts[f"known_{name}_admitted"]+=gains[ix]
            counts[f"known_{name}_evicted"]+=losses[ix]
        counts["queries_with_known_exact_gain"]+=gains[0]>losses[0]
        counts["queries_with_known_exact_loss"]+=gains[0]<losses[0]
    counts["net_known_exact"]=counts["known_exact_admitted"]-counts["known_exact_evicted"]
    counts["net_known_irrelevant"]=counts["known_irrelevant_admitted"]-counts["known_irrelevant_evicted"]
    return dict(counts)


def rerank_probe(o, model, base, alt, truth, params, queries, titles, test):
    from verifier_cache import assets, run as rerank
    retriever, tokenizer = assets(o.cache)
    rng=np.random.default_rng(546)
    if o.rerank_judged_exact_only:
        sampled=[q for q in test if any(truth[q].get(j)==3 for j in policies(q,base,alt,*params)[1])]
    else:
        sampled=sorted(rng.choice(test,min(o.rerank_queries,len(test)),replace=False))
    total=Counter({key:0 for key in ("queries","candidate_lists_changed","head_lists_changed",
                                     "known_exact_gained","known_exact_lost",
                                     "known_irrelevant_gained","known_irrelevant_lost")})
    for q in sampled:
        total["queries"]+=1
        original,picks=policies(q,base,alt,*params)
        if not picks:
            continue
        total["candidate_lists_changed"]+=1
        edited=original[:-len(picks)]+picks
        ids=sorted(set(original)|set(edited))
        logits,_=rerank([(queries[q],titles[j]) for j in ids],retriever,tokenizer,o.threads,
                        want_hidden=False,isolate_indices=range(len(ids)) if o.singleton else ())
        scores=dict(zip(ids,map(float,logits)))
        a,b=(sorted(order,key=lambda j:-scores[j])[:10] for order in (original,edited))
        entered,left=set(b)-set(a),set(a)-set(b)
        total["head_lists_changed"]+=bool(entered)
        for grade,key in ((3,"known_exact"),(0,"known_irrelevant")):
            total[f"{key}_gained"]+=sum(truth[q].get(j)==grade for j in entered)
            total[f"{key}_lost"]+=sum(truth[q].get(j)==grade for j in left)
        if total["candidate_lists_changed"]%8==0:
            print(f"{model}: reranked {total['candidate_lists_changed']} changed lists",flush=True)
    return {"paired_query_sample":len(sampled),"mode":"singleton" if o.singleton else "shared length-sorted batches",
            **({"sample_definition":"All held-out queries with at least one judged Exact admitted by the already frozen policy; diagnostic selection only."}
               if o.rerank_judged_exact_only else {"sample_seed":546}),"observed_label_changes":dict(total)}


def run(o):
    from tokenizers import Tokenizer
    models=json.loads(Path("models.json").read_text())
    original_q=None
    ranks={}
    for name in (("e5","bge") if o.dataset=="wands" else ("e5","bge","minilm")):
        cfg=models[name]
        opts=argparse.Namespace(cache=o.cache,model=name,threads=o.threads,dataset=o.dataset)
        if o.dataset=="wands":
            from model_crossover import setup
            from wands_transfer import data, held_out, normalized_query
            q,titles,_,truth,_,_=data(o.cache)
            ranked=sorted((i for i,s in enumerate(q) if not held_out(s)),
                          key=lambda i:hashlib.sha256(("tail-complement:"+normalized_query(q[i])).encode()).digest())
            groups={"fit":ranked[32:],"val":ranked[:32],"test":[i for i,s in enumerate(q) if held_out(s)]}
            source,d,_,length=setup(opts,cfg)
            assert source==q
        else:
            q,titles,d,truth,groups=esci_inputs(opts,cfg)
            length=128
        if original_q is not None:
            assert q==original_q and titles==original_titles and truth==original_truth
        original_q,original_titles,original_truth=q,titles,truth
        folder=o.cache/"models"/(name+"-"+cfg["revision"][:8])
        key=hashlib.sha256(json.dumps([cfg,q,titles],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
        rank_path=o.cache/f"complementary-{key}.npy"
        if rank_path.exists():
            ranks[name]=np.load(rank_path,allow_pickle=False)
        else:
            tk=Tokenizer.from_file(str(folder/"tokenizer.json"))
            tk.enable_truncation(max_length=length)
            tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
            z=unit(raw_vectors(str(folder/"model.onnx"),tk,cfg,q,o.threads))
            ranks[name]=orders(z@d.T,2000)
            pending=rank_path.with_name(rank_path.stem+f".{os.getpid()}.npy")
            np.save(pending,ranks[name],allow_pickle=False)
            pending.replace(rank_path)
        print(f"{name}: froze independently scored top-2,000 lists",flush=True)
    outcomes={}
    risk_controls={}
    # Restricted to primary ranks 501–2,000, with two slots as in the repair controls.
    grid=[(mode,pool,limit,2,coef) for mode,coef in (("alternate",0.),("rrf",1.))
          for limit in (1000,2000) for pool in (10,25,50,100)]
    for model,base in ranks.items():
        trials=[]
        for alt,other in ranks.items():
            if alt==model:
                continue
            for params in grid:
                fit=evaluate(groups["fit"],base,other,truth,params)
                val=evaluate(groups["val"],base,other,truth,params)
                trials.append((alt,params,fit,val))
        fit_shortlist=sorted(trials,key=lambda r:(-r[2]["net_known_exact"],r[2]["net_known_irrelevant"],r[2]["candidates_replaced"]))[:6]
        alt,params,fit,val=min(fit_shortlist,key=lambda r:(-r[3]["net_known_exact"],r[3]["net_known_irrelevant"],r[3]["candidates_replaced"]))
        test=evaluate(groups["test"],base,ranks[alt],truth,params)
        outcomes[model]={"alternate":alt,"parameters":dict(zip(("mode","alternate_pool","primary_limit","swap_limit","primary_rrf_weight"),params)),
                         "fit":fit,"validation":val,"test":test}
        print(json.dumps({model:outcomes[model]}),flush=True)
        abstain=(model,("alternate",0,2000,2,0.),
                 evaluate(groups["fit"],base,base,truth,("alternate",0,2000,2,0.)),
                 evaluate(groups["val"],base,base,truth,("alternate",0,2000,2,0.)))
        for penalty in (0.002,0.01):
            def penalized(v):
                return (-(v["net_known_exact"]-v["net_known_irrelevant"]-penalty*v["candidates_replaced"]),
                        v["candidates_replaced"])
            sparse=sorted([*trials,abstain],key=lambda r:penalized(r[2]))[:6]
            # Keep the abstention control available even if it missed the fit shortlist.
            alternate,control,fit_r,val_r=min([*sparse,abstain],key=lambda r:penalized(r[3]))
            results=evaluate(groups["test"],base,ranks[alternate],truth,control)
            risk_controls.setdefault(model,{})[str(penalty)]={
                "alternate":alternate,"parameters":dict(zip(("mode","alternate_pool","primary_limit","swap_limit","primary_rrf_weight"),control)),
                "fit":fit_r,"validation":val_r,"test":results}
    out={"scope":"Only replacement candidates originally between ranks 501 and 2,000 in the primary retriever may enter. At most two candidates replace the bottom of the fixed top 500. Candidate selection uses no relevance labels at test time. Counts cover observed labels only, not entire candidate quality or reranker relevance.",
         "selection":"Best six settings by fit net judged Exact, tie-break fewer net Irrelevant and replacements; choose on disjoint validation using same comparator before looking at test.",
         "results":outcomes,
         "risk_controls":{"objective":"net judged Exact minus net judged Irrelevant minus penalty per replacement; same fit/validation process with abstention available","results":risk_controls}}
    if o.dataset!="esci":
        out["dataset"]=o.dataset
    if o.rerank_model:
        for model in o.rerank_model:
            result=outcomes[model]
            cfg=result["parameters"]
            params=tuple(cfg[k] for k in ("mode","alternate_pool","primary_limit","swap_limit","primary_rrf_weight"))
            result["frozen_rerank_probe"]=rerank_probe(o,model,ranks[model],ranks[result["alternate"]],truth,
                                                     params,q,titles,groups["test"])
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-complementary-tails.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--dataset",choices=("esci","wands"),default="esci")
    p.add_argument("--rerank-model",nargs="+",choices=("e5","bge","minilm"))
    p.add_argument("--rerank-queries",type=int,default=64)
    p.add_argument("--rerank-judged-exact-only",action="store_true",
                   help="Diagnostic only: check every held-out list where the locked policy admits a judged Exact.")
    p.add_argument("--singleton",action="store_true")
    run(p.parse_args())
