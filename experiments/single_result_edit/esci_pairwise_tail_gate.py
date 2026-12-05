"""Train a tiny pairwise selector for ESCI reserve items, leaving the encoders frozen."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from token_two_sided_eligibility import esci_inputs

WORD=re.compile(r"[a-z0-9]+")


def vocabulary(text):
    return set(WORD.findall(text.lower()))


def candidates(root,support,query,titles,alternate_pool=100,allow_retrieved=False,known_ids=None):
    search={int(j):r for r,j in enumerate(root,1)}
    qt=vocabulary(query)
    result=[]
    for alt,j in enumerate(support[:alternate_pool],1):
        j=int(j)
        pos=search.get(j)
        if pos is None or (not allow_retrieved and pos<=500) or (known_ids is not None and j not in known_ids):
            continue
        dt=titles[j]
        inter=len(qt&dt)
        feats=[-np.log(alt),-np.log(pos),inter/max(1,len(qt)),
               inter/max(1,len(dt)),float(bool(qt) and qt<=dt),len(qt),len(dt)]
        result.append((j,feats))
    return result


def report(samples,base,truth,ids,cut,count):
    stats=Counter({k:0 for k in ("queries","changed_queries","candidates_replaced","net_known_exact","net_known_irrelevant")})
    for i in ids:
        stats["queries"]+=1
        proposed=[j for j,score in samples[i] if score>=cut][:count]
        if not proposed or not count:
            continue
        evicted=base[i,500-len(proposed):500]
        stats["changed_queries"]+=1
        stats["candidates_replaced"]+=len(proposed)
        for grade,k in ((3,"net_known_exact"),(0,"net_known_irrelevant")):
            stats[k]+=sum(truth[i].get(j)==grade for j in proposed)-sum(truth[i].get(int(j))==grade for j in evicted)
    return dict(stats)


def verify_head(o, ranked, primary, q, products, truth, test, count, cutoff):
    from esci_downstream_selected_ann import BGE_RERANKER_ID, BGE_RERANKER_REV, reranker_assets
    from verifier_cache import run as rerank
    scorer, token_path=reranker_assets(o.cache,o.cross_encoder)
    result=Counter({k:0 for k in ("candidate_lists_changed","head_lists_changed","known_exact_gained","known_exact_lost",
                                  "known_irrelevant_gained","known_irrelevant_lost")})
    for i in test:
        selected=[j for j,score in ranked[i] if score>=cutoff][:count]
        if not selected:
            continue
        original=list(map(int,primary[i,:500]))
        replacement=original[:-len(selected)]+selected
        ids=sorted(set(original)|set(replacement))
        logits,_=rerank([(q[i],products[j]) for j in ids],scorer,token_path,o.threads,want_hidden=False,
                        isolate_indices=range(len(ids)) if o.rerank_singleton else ())
        shared=dict(zip(ids,map(float,logits)))
        old,new=(set(sorted(candidate_set,key=lambda j:-shared[j])[:10]) for candidate_set in (original,replacement))
        added=new-old
        removed=old-new
        result["candidate_lists_changed"]+=1
        result["head_lists_changed"]+=bool(added)
        for grade,k in ((3,"known_exact"),(0,"known_irrelevant")):
            result[f"{k}_gained"]+=sum(truth[i].get(j)==grade for j in added)
            result[f"{k}_lost"]+=sum(truth[i].get(j)==grade for j in removed)
        if result["candidate_lists_changed"]%8==0:
            print(f"Replayed {result['candidate_lists_changed']} changed test lists",flush=True)
    return {"query_count":len(test),"scope":"All held-out queries. Score each changed baseline/treatment union once with the same frozen cross-encoder.",
            "batch_policy":"one pair per inference" if o.rerank_singleton else "shared length-sorted batches",
            **({"cross_encoder":{"model":BGE_RERANKER_ID,"revision":BGE_RERANKER_REV}} if o.cross_encoder=="bge" else {}),
            "observed_head_changes":dict(result)}


def run(o):
    models=json.loads(Path("models.json").read_text())
    order={}
    for model in (o.primary,o.alternate):
        cfg=models[model]
        args=argparse.Namespace(cache=o.cache,model=model,threads=o.threads)
        if o.dataset=="wands":
            if model=="minilm":
                raise ValueError("WANDS tail cache currently contains E5 and BGE")
            from wands_transfer import data, held_out, normalized_query
            q,products,_,truth,_,_=data(o.cache)
            split=sorted((i for i,s in enumerate(q) if not held_out(s)),
                         key=lambda i:hashlib.sha256(("tail-complement:"+normalized_query(q[i])).encode()).digest())
            groups={"fit":split[32:],"val":split[:32],"test":[i for i,s in enumerate(q) if held_out(s)]}
        else:
            q,products,_,truth,groups=esci_inputs(args,cfg)
        key=hashlib.sha256(json.dumps([cfg,q,products],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
        path=o.cache/f"complementary-{key}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Run esci_complementary_tails.py with the same cache first: {model}")
        order[model]=np.load(path,allow_pickle=False)
    titles=[vocabulary(t) for t in products]
    row=[candidates(order[o.primary][i],order[o.alternate][i],query,titles) for i,query in enumerate(q)]
    if o.fit_pool=="eligible":
        fit_rows={i:row[i] for i in groups["fit"]}
    else:
        fit_rows={i:candidates(order[o.primary][i],order[o.alternate][i],q[i],titles,
                               alternate_pool=2000,allow_retrieved=o.fit_pool=="all-ranked",known_ids=truth[i])
                  for i in groups["fit"]}
    features=[xy for i in groups["fit"] for j,xy in fit_rows[i] if j in truth[i]]
    scaler=StandardScaler().fit(np.asarray(features))
    observations=[]
    weights=[]
    fit_groups=0
    possible_preferences=0
    for i in groups["fit"]:
        seen=[(j,xy) for j,xy in fit_rows[i] if j in truth[i]]
        standardized=scaler.transform([xy for j,xy in seen]) if seen else []
        h=[(truth[i][j],y) for (j,_),y in zip(seen,standardized)]
        if o.pairs_per_query:
            groups_by_grade={}
            for grade,vector in h:
                groups_by_grade.setdefault(grade,[]).append(vector)
            blocks=[(x,y) for a,x in groups_by_grade.items() for b,y in groups_by_grade.items() if a>b]
            size=sum(len(a)*len(b) for a,b in blocks)
            budget=min(size,o.pairs_per_query)
            indices=np.sort(np.random.default_rng(546+int(i)).choice(size,budget,replace=False)) if budget else np.array([])
            pairs=[]
            offset=0
            for x,y in blocks:
                bound=offset+len(x)*len(y)
                selected=indices[(indices>=offset)&(indices<bound)]-offset
                pairs.extend(x[k//len(y)]-y[k%len(y)] for k in selected)
                offset=bound
            possible_preferences+=size
        else:
            pairs=[a-b for z,a in h for k,b in h if z>k]
            possible_preferences+=len(pairs)
        if pairs:
            fit_groups+=1
            observations.extend(pairs)
            weights.extend([1/len(pairs)]*len(pairs))
    if not observations:
        raise ValueError("No labeled preference pairs")
    X=np.asarray(observations)
    model=LogisticRegression(C=1,fit_intercept=False,random_state=546)
    model.fit(np.vstack((X,-X)),np.repeat([1,0],len(X)),sample_weight=np.tile(weights,2))
    ranked=[]
    for item_features in row:
        if not item_features:
            ranked.append([])
            continue
        js,feats=zip(*item_features)
        z=model.decision_function(scaler.transform(feats))
        ranked.append(sorted(zip(js,map(float,z)),key=lambda x:(-x[1],x[0])))
    variants={}
    for penalty in (0.,.002,.01):
        def preference(r):
            return (-(r["net_known_exact"]-r["net_known_irrelevant"]-penalty*r["candidates_replaced"]),
                    r["candidates_replaced"])
        grid=[(k,t,report(ranked,order[o.primary],truth,groups["val"],t,k)) for k in (0,1,2)
              for t in (-1.,-.5,0.,.25,.5,1.,2.)]
        k,t,val=min(grid,key=lambda rec: preference(rec[2]))
        variants[str(penalty)]={"max_swaps":k,"minimum_margin":t,
                                "validation":val,"test":report(ranked,order[o.primary],truth,groups["test"],t,k)}
    result={"scope":"Pairwise logistic loss on graded candidate pairs from fit queries only. Candidate supply is other encoder's top100 and primary ranks501–2000. No unjudged labels are treated as irrelevant. Hyperparameters for abstention selected on validation, then measured on held-out test. Encoders and reranker unchanged.",
            "primary":o.primary,"alternate":o.alternate,"fit_queries_with_grade_preferences":fit_groups,
            "fit_preference_pairs":len(X),"features":["alternate rank","primary rank","query token coverage","title token coverage","all query tokens present","query distinct tokens","title distinct tokens"],
            "standardized_feature_weights":model.coef_[0].tolist(),"scaler_mean":scaler.mean_.tolist(),
            "scaler_scale":scaler.scale_.tolist(),"variants":variants}
    if o.dataset!="esci":
        result["dataset"]=o.dataset
    if o.pairs_per_query:
        result.update({"fit_preference_pair_universe":possible_preferences,
                       "uniform_pair_cap_per_fit_query":o.pairs_per_query,"pair_sampling_seed":"546 + fit query index"})
    if o.rerank:
        gate=variants["0.0"]
        result["frozen_reranker"]=verify_head(o,ranked,order[o.primary],q,products,truth,groups["test"],
                                              gate["max_swaps"],gate["minimum_margin"])
    if o.fit_pool!="eligible":
        result["fit_pool"]=o.fit_pool
        result["scope"] += " Expanded the training pool only; candidate supply at test time stayed fixed."
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--primary",choices=("e5","bge","minilm"),default="e5")
    p.add_argument("--alternate",choices=("e5","bge","minilm"),default="bge")
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-pairwise-tail-gate.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--rerank",action="store_true",help="Audit the selected gate using the frozen cross-encoder on every held-out list.")
    p.add_argument("--rerank-singleton",action="store_true",help="Re-score in singleton batches for independence from the other candidates.")
    p.add_argument("--cross-encoder",choices=("minilm","bge"),default="minilm")
    p.add_argument("--pairs-per-query",type=int,default=0,help="Deterministically sample up to this many graded pairs within each fit query.")
    p.add_argument("--fit-pool",choices=("eligible","reserve-only","all-ranked"),default="eligible")
    p.add_argument("--dataset",choices=("esci","wands"),default="esci")
    o=p.parse_args()
    if o.primary==o.alternate:
        p.error("The retrievers must differ")
    if o.rerank_singleton and not o.rerank:
        p.error("--rerank-singleton requires --rerank")
    run(o)
