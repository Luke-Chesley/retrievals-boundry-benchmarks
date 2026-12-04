"""Offline label-assisted swap ceilings for a fixed downstream ranker.

Ranks 501–2,000 are eligible entrants. The index and budget of 500 candidates
are fixed. The MiniLM oracle optimizes actual discounted gain, not score or
set gain; it sees qrels and is deliberately not a deployable policy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import BM25, bootstrap, dataset as load_dataset, encode
from weight_edit import DATA, MODELS
from weight_lab import bundle

BUDGETS = (10, 25, 50)
CANDIDATES = 500
POOL = 2000
TOP = 10
DISCOUNT = 1 / np.log2(np.arange(2, TOP + 2))


def grade_swap(grades, budget, cutoff=CANDIDATES, protect=250):
    """Promote the highest grades, remove lowest grades (weaker retrieval rank first)."""
    base = np.arange(cutoff)
    outside = np.arange(cutoff, len(grades))
    inside = base[protect:]
    best = outside[np.lexsort((outside, -grades[outside]))]
    worst = inside[np.lexsort((-inside, grades[inside]))]
    i = min(budget, len(best), len(worst))
    good = grades[best[:i]] > grades[worst[:i]]
    keep = np.ones(len(grades), dtype=bool)
    keep[cutoff:] = False
    keep[best[:i][good]] = True
    keep[worst[:i][good]] = False
    return keep


def exact_dcg(gains, order, cutoff=CANDIDATES, protect=250, budgets=BUDGETS, head=TOP, locks=()):
    """Exact maximum DCG for each budget and frozen reranking order.

    Scan the downstream order. Before the final top-k is full, a state
    consists of admitted count and incoming count. Rejected old count is
    determined by these and the processed old count. Once top-k fills,
    check that remaining eligible elements can balance admissions and
    rejections, then record the DCG for their minimum feasible swap budget.
    No gains outside the top-k depend on any remaining decision.
    """
    k = max(budgets)
    discounts = 1 / np.log2(np.arange(2, head + 2))
    state = np.full((head, k + 1), -np.inf)
    state[0, 0] = 0
    finished = np.full(k + 1, -np.inf)
    admitted = np.arange(head)[:, None]
    incoming = np.arange(k + 1)[None, :]
    old_seen = 0
    locked = np.arange(len(gains)) < protect
    locked[np.asarray(locks, dtype=int)] = True
    old_left = cutoff - int(locked[:cutoff].sum())
    new_left = len(order) - cutoff
    for p in order:
        old = p < cutoff
        old_seen += int(old)
        old_left -= int(old and not locked[p])
        new_left -= int(not old)
        previous_incoming = slice(None) if old else slice(None, -1)
        next_incoming = slice(None) if old else slice(1, None)
        current_gain = gains[p] * discounts
        full = state[-1, previous_incoming] + current_gain[-1]
        i = incoming[0, next_incoming]
        r = old_seen + i - head
        needed = np.maximum(i, r)
        valid = (r >= 0) & (needed <= k) & (r - i <= new_left) & (i - r <= old_left)
        np.maximum.at(finished, needed[valid], full[valid])
        # Skips are allowed for entrants and unprotected original items.
        new = state.copy() if not locked[p] else np.full_like(state, -np.inf)
        new[1:, next_incoming] = np.maximum(
            new[1:, next_incoming],
            state[:-1, previous_incoming] + current_gain[:-1, None],
        )
        rejected = old_seen + incoming - admitted
        new[(rejected < 0) | (rejected > k)] = -np.inf
        state = new
        if old_seen >= head + k:
            break
    return np.maximum.accumulate(finished)[list(budgets)]


def dcg_rank(gains, rerank_order, keep=None):
    if keep is not None:
        rerank_order = rerank_order[keep[rerank_order]]
    return float(gains[rerank_order[:TOP]] @ DISCOUNT)


def summarize(deltas):
    deltas = np.asarray(deltas)
    return dict(delta=float(deltas.mean()), ci=[float(v) for v in bootstrap(deltas, 1234)],
                changed_queries=int((abs(deltas) > 1e-10).sum()),
                helped_queries=int((deltas > 1e-10).sum()), harmed_queries=int((deltas < -1e-10).sum()))


def experiment(cache, config, dataset, base, threads, lexical):
    b = bundle(cache,base,config,dataset,threads,fit_test=False)
    q = encode(cache,base,config[base],b["texts"],True,40,threads,128,dataset)
    ranks = np.argsort(-(q@b["doc"].T),axis=1,kind="stable")[:,:POOL]
    primary = []
    exact = {label: [[] for _ in BUDGETS] for label in ("tail", "all")}
    heuristic = {label: [[] for _ in BUDGETS] for label in ("tail", "all")}
    setgain = {label: [[] for _ in BUDGETS] for label in ("tail", "all")}
    includes_judged = []
    missed = []
    candidate_oracle_delta, depth_oracle_delta, candidate_improvement = [], [], []
    all_rerank_delta = []
    insertion_ceiling, lex_delta, rrf_delta, rrf_ceiling = [], [], [], []
    for i, ranked in enumerate(ranks):
        grades = b["labels"][i,ranked]
        gain = np.exp2(grades.astype(float))-1
        denom = b["rank_denom"][i]
        rerank = np.argsort(-b["side"][i,ranked],kind="stable")
        current = dcg_rank(gain,rerank, np.arange(len(ranked)) < CANDIDATES) / denom
        primary.append(current)
        # This version cannot evict anything already in MiniLM's top 10,
        # so gains require introducing new items into that top 10.
        locks = rerank[rerank < CANDIDATES][:TOP]
        inserted = exact_dcg(gain,rerank,protect=250,budgets=(25,),locks=locks)[0]/denom-current
        insertion_ceiling.append(inserted)
        # Fixed union-based lexical/dense reciprocal-rank fusion. Its rankings
        # do not change as the candidates selected from the union change.
        lex_order = np.argsort(-lexical[i,ranked],kind="stable")
        fused = np.empty(len(ranked),dtype=np.float64)
        fused[rerank] = 1/(60+np.arange(1,len(ranked)+1))
        fused[lex_order] += 1/(60+np.arange(1,len(ranked)+1))
        alt = np.argsort(-fused,kind="stable")
        keep_base=np.arange(len(ranked))<CANDIDATES
        lex_delta.append(dcg_rank(gain,lex_order,keep_base)/denom-current)
        alt_base=dcg_rank(gain,alt,keep_base)/denom
        rrf_delta.append(alt_base-current)
        rrf_ceiling.append(exact_dcg(gain,alt,protect=250,budgets=(25,))[0]/denom-alt_base)
        includes_judged.append(bool((grades[CANDIDATES:] > 0).any()))
        missed.append(int((grades[CANDIDATES:] > 0).sum()))
        ideal500 = np.sort(gain[:CANDIDATES])[::-1][:TOP] @ DISCOUNT / denom
        ideal2000 = np.sort(gain)[::-1][:TOP] @ DISCOUNT / denom
        candidate_oracle_delta.append(ideal500-current)
        depth_oracle_delta.append(ideal2000-current)
        candidate_improvement.append(ideal2000-ideal500)
        all_rerank_delta.append(dcg_rank(gain,rerank)/denom-current)
        for label, protect in (("tail",250),("all",0)):
            perfect=exact_dcg(gain,rerank,protect=protect)/denom-current
            assert (perfect >= -1e-10).all()
            assert (perfect <= ideal2000-current+1e-10).all()
            for j, budget in enumerate(BUDGETS):
                keep=grade_swap(grades,budget,protect=protect)
                assert keep.sum() == CANDIDATES
                assert keep[:protect].all()
                assert keep[CANDIDATES:].sum() <= budget
                swapped=dcg_rank(gain,rerank,keep)/denom-current
                assert swapped <= perfect[j]+1e-10
                heuristic[label][j].append(swapped)
                exact[label][j].append(perfect[j])
                setgain[label][j].append((gain[keep].sum()-gain[:CANDIDATES].sum())/b["set_denom"][i])
    result = dict(
        n_queries=len(primary), mini_ndcg10_baseline=float(np.mean(primary)),
        queries_with_judged_miss=int(np.sum(includes_judged)), mean_judged_misses=float(np.mean(missed)),
        existing500_qrel_reranker=summarize(candidate_oracle_delta),
        depth2000_qrel_reranker=summarize(depth_oracle_delta),
        depth2000_vs500_qrel_reranker=summarize(candidate_improvement),
        depth2000_minilm_no_budget=summarize(all_rerank_delta),
        minilm_top10_locked_insertion_ceiling_budget25=summarize(insertion_ceiling),
        bm25_only_vs_minilm_baseline=summarize(lex_delta),
        minilm_bm25_fusion_vs_minilm_baseline=summarize(rrf_delta),
        minilm_bm25_fusion_own_ceiling_budget25=summarize(rrf_ceiling),
        controlled={},
    )
    for label in exact:
        result["controlled"][label]={
            str(k): {"exact_minilm_ceiling_ndcg10": summarize(exact[label][j]),
                     "grade_swap_ndcg10": summarize(heuristic[label][j]),
                     "grade_swap_setgain500": summarize(setgain[label][j])}
            for j,k in enumerate(BUDGETS)
        }
    return result


def run(cache, out, datasets, models, threads):
    config=json.loads(Path("models.json").read_text())
    results={}
    for ds in datasets:
        results[ds]={}
        _, corpus, queries, _, test, _=load_dataset(cache,ds)
        test_texts=[queries[k] for k in sorted(test) if any(v>0 for v in test[k].values())]
        lexical=BM25(corpus)(test_texts)
        for model in models:
            results[ds][model]=experiment(cache,config,ds,model,threads,lexical)
            a=results[ds][model]
            print(ds, model, "MiniLM base", round(a["mini_ndcg10_baseline"],4),
                  "exact ceiling", [round(100*a["controlled"]["tail"][str(k)]["exact_minilm_ceiling_ndcg10"]["delta"],2) for k in BUDGETS],flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/ranker_followup/oracle.json"))
    p.add_argument("--datasets",nargs="+",choices=(*DATA,"fiqa"),default=DATA)
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--threads",type=int,default=2)
    o=p.parse_args()
    run(o.cache,o.out,o.datasets,o.models,o.threads)
