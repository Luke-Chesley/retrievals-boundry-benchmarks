# How much can perfect candidate swaps help a frozen ranker?

On 623 held-out NFCorpus and SciFact queries, there was little downstream
upside in **tail-only** swaps, even with relevance labels and an exact
search. The same labels suggest much more upside in ranking the existing
500 better. A label-free BM25 + MiniLM rank fusion also improved the actual
downstream results on these same candidate sets.

## Budget 25, preserve the retrieval top 250

Each query starts with the frozen BGE or E5 top 500. An edit can substitute
at most 25 items from retrieval ranks 501–2,000 into ranks 251–500. All
numbers are percentage-point changes with nominal paired 95% bootstrap
intervals. Score changes use the original frozen MiniLM ranker in each column.

| Data | Retriever | Grade swap SetGain@500 | Grade swap nDCG@10 | Exact nDCG@10 ceiling | Exact nDCG@10, also protect original MiniLM top 10 |
|---|---|---:|---:|---:|---:|
| nfcorpus | bge | +30.51 [+28.01, +33.23] | +0.15 [+0.01, +0.36] | +0.77 [+0.44, +1.18] | +0.21 [+0.04, +0.43] |
| nfcorpus | e5 | +31.95 [+29.48, +34.54] | +0.16 [+0.03, +0.36] | +0.46 [+0.22, +0.78] | +0.16 [+0.03, +0.35] |
| scifact | bge | +2.00 [+0.67, +3.67] | +0.00 [+0.00, +0.00] | +0.08 [+0.01, +0.21] | +0.00 [+0.00, +0.00] |
| scifact | e5 | +2.33 [+0.67, +4.33] | +0.11 [+0.00, +0.33] | +0.50 [+0.12, +0.98] | +0.11 [+0.00, +0.33] |

The exact protected-tail ceiling was unchanged at 10, 25, or 50 swaps for all
four dataset/retriever combinations. The grade swap improved top-500 relevance
substantially on NFCorpus, but the new items largely stayed below MiniLM's top 10.
Protecting MiniLM's original top 10 as well prevents gaining by deleting those
items, so any remaining gain must involve reranking an entrant into the top 10.

## Does the ranker have access to better answers already?

All columns below are changes to downstream nDCG@10. The unrestricted swap
condition permits deleting original retrieval ranks 1–500 but still uses
only entrants from 501–2,000 and a maximum of 25 swaps.

| Data | Retriever | Exact unrestricted swap ceiling | Label-oracle rerank original 500 | Extra label-oracle headroom from top 2,000 | BM25 only on original 500 | BM25 + MiniLM fusion on original 500 |
|---|---|---:|---:|---:|---:|---:|
| nfcorpus | bge | +20.20 [+18.02, +22.42] | +44.60 [+41.27, +47.84] | +18.09 [+15.37, +21.06] | +1.00 [-1.01, +3.27] | +1.76 [+0.41, +3.20] |
| nfcorpus | e5 | +20.14 [+18.00, +22.30] | +43.23 [+39.92, +46.56] | +19.75 [+16.93, +22.72] | +0.03 [-1.97, +2.10] | +1.45 [+0.10, +2.87] |
| scifact | bge | +22.87 [+19.51, +26.54] | +35.46 [+30.96, +39.99] | +2.00 [+0.67, +3.67] | +4.19 [+0.04, +8.37] | +5.46 [+2.65, +8.23] |
| scifact | e5 | +23.20 [+19.88, +26.89] | +34.09 [+29.88, +38.55] | +2.33 [+0.67, +4.33] | +3.87 [-0.27, +8.00] | +5.78 [+2.93, +8.56] |

The unrestricted oracle is not a proposed retrieval policy: it can use test
labels to delete high-scoring MiniLM results and expose already-retrieved
relevant items. Label-oracle reranking of the original 500 also does not
reflect deployable performance. The fusion probe is deployable in spirit:
it uses equally weighted reciprocal-rank fusion:
`1 / (60 + MiniLM_rank) + 1 / (60 + BM25_rank)`, with 1-based ranks and
a fixed offset 60. No component weights or offset were tuned; the single
formula was chosen as a diagnostic, not selected by comparing settings.
Ranks are computed once on the fixed original retrieval top 2,000, and the
fusion and BM25-only control each order exactly the same starting 500.
Neither sees relevance grades. As tested, it still computes both scores over
2,000 documents; this experiment does not claim unchanged serving cost.
Even the fusion's own protected 25-swap ceiling was at most 0.68 points.

## Reproduce and audit

```bash
OPENBLAS_NUM_THREADS=2 python ranker_oracle.py --cache cache --threads 2
python -m unittest discover -s tests -p test_ranker_oracle.py
```

See [per-condition metrics](oracle.json) for baselines, all budgets, and the
numbers of helped and harmed queries. Grade-driven swaps choose highest
outside grades and lowest eligible inside grades, breaking ties in favor of
high first-stage ranks for promotions and low ranks for evictions. The exact
search scans the fixed MiniLM ranking. Each state represents the number of
selected items and incoming items; removals are implied by the number of
baseline items processed. When the final top 10 fills, the state is feasible
only if the remaining items can fill the 500-candidate quota within budget.
The unit tests compare the search with exhaustive enumeration of small pools.

These are ceilings on measured benchmark gain, not on real-world relevance:
unjudged items contribute zero gain, candidate and score order are fixed,
and only this specific ranker, pool, and swap policy are bounded. The test
sets were used diagnostically and intervals do not adjust for repeated
experiments.
