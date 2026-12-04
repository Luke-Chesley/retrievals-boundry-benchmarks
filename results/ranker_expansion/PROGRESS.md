# Expansion: fresh counterargument retrieval and a cross-encoder

The [previous round](../ranker_followup/PROGRESS.md) favored BM25 + MiniLM
fusion over candidate-tail editing. This expansion tests transfer rather
than choosing another recipe on the same test labels.

- Run frozen BGE and E5 on all 1,406 BEIR ArguAna test queries against all
  8,674 documents. Exclude identical query/document IDs, following the
  benchmark convention. No ArguAna labels are used for fitting or selection.
- Compare BM25, frozen MiniLM bi-encoder, the earlier fixed two-way reciprocal
  rank fusion, and fixed three-way fusion including first-stage ranking.
  Every ranking uses the same 500 candidates for a given retriever and query.
- Compare a public MS MARCO MiniLM L6 cross-encoder against the fixed fusion
  on pre-specified hash cohorts. Score only the fusion's top 40 of the 500
  with the cross-encoder. Compare replacement to an equal-weight blend
  with the original shortlist ranks. This adds compute and is not a
  claim of latency parity.
- Replay the previously selected E5 distillation edit on ArguAna without
  retuning it. Keep this candidate-set change separate from the reranking
  comparisons.

NFCorpus and SciFact are reused diagnostics. ArguAna is new to this
experimental series, not a guarantee that pretrained models never saw it.
FiQA indexing and the earlier transfer test are tracked separately.

## Fit-only adaptive fusion

The learned fusion uses 11 small ranking features: the three input ranks,
normalized dense and lexical scores, agreement, and interactions with
query length and lexical coverage. It is trained by pairwise logistic
loss on the previous fit split only, with hard and random negatives.
Six specifications were selected on the separate previous validation
queries, with fixed two-way RRF available as a fallback. ArguAna is not
used to pick coefficients or settings.

The validation-selected context model beat fixed two-way RRF on the
reused tests: **+2.40 nDCG@10 points** on NFCorpus [+1.41, +3.33] and
**+3.85 points** on SciFact [+2.21, +5.58]. This is a second-stage learned
reranker, not an edit to E5. The endpoint for the fresh transfer question
is the untouched ArguAna test, not these in-domain results.

For the cross-encoder cost comparison, also replay the first 10 and first
20 scores of each 40-item shortlist. They are fixed budget points, not test
selection. Compare learned fusion on the identical hash cohorts as a
paired control. The lower-budget rows represent cheaper policies; the
experiment computes the largest budget once to share scores.

## Inputs

- [BEIR ArguAna dataset](https://huggingface.co/datasets/BeIR/arguana); published BEIR ZIP MD5 is `8ad3e3c2a5867cdced806d6503f29b99`.
- [MS MARCO MiniLM L6 v2 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), pinned revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, publisher's AVX2 quantized ONNX file. Query and document are jointly encoded, up to 192 tokens per pair. No supervision from the evaluation datasets is added to this cross-encoder.

## First full ArguAna result: lexical candidate control

Using BM25 to select the same 500 candidates for both rankers, replacing
MiniLM-only ranking with fixed two-way fusion increased nDCG@10 from
0.4926 to 0.5090, **+1.63 points** (paired nominal 95% CI +0.08 to +3.27).
All 1,406 queries and the entire 8,674-document corpus are included.
Recall@500 was 95.95% for both by construction. BM25-only ranking was
worse than MiniLM-only (−8.12 points). This supports the fusion transferring
to a different domain with a lexical first stage; it does not yet validate
the learned fusion or the E5 edit there. See [the lexical-first control](arguana-lexical-first.json).

## Cross-encoder versus the learned fusion on matched queries

On the same 256 E5 queries per dataset, reranking the fusion shortlist
with cross-encoder scores alone (40 pairs) moved nDCG@10 by **+1.81 points**
on NFCorpus [+0.46, +3.09] and **−1.89 points** on SciFact [−5.21, +1.51]
versus fixed two-way fusion. The lightweight learned fusion moved **+2.70**
and **+3.89 points** on these identical cohorts. A label-perfect reorder
of just the 40 had over 22 points of headroom on both, so the limited
candidate shortlist does not explain all of the remaining ranker gap.
See [the report](RESULTS.md) for 10/20/40, mixtures, and paired comparisons.

## Completed: full ArguAna transfer

The unchanged validation-selected learned fusion improved over fixed two-way RRF by **+3.35 nDCG@10 points** on E5's fixed 500 [+2.50, +4.19] and **+2.79** on BGE's fixed 500 [+2.02, +3.54], across all 1,406 test queries. However, fixed **three-way** reciprocal rank fusion, which also adds first-stage rank, was numerically stronger still: versus frozen MiniLM, fixed three-way gained +6.13 (E5) and +6.35 (BGE), while learned fusion gained +5.66 and +5.34. The win is over the simpler two-way policy, not evidence learned fusion is necessary. The earlier E5 edit did not improve transfer: recall@500 moved −0.28 points [−0.71, +0.07], and fused nDCG@10 +0.12 [−0.08, +0.33].

On the disjoint-from-training **256-query cohort** for cost comparison, adding 20 cross-encoder scores as a blend gained **+4.38** nDCG points over fixed two-way RRF [+1.77, +7.26] but only **+1.76** over lightweight learned fusion [−1.06, +4.64]. Scoring 40 instead gave no larger point estimate; using the 40 cross-encoder scores by themselves lost 1.48 points versus fixed two-way RRF [−6.25, +3.16]. Given the full-query results, a prospective comparison should include fixed three-way fusion as a strong low-cost baseline. These results do not establish benefit from cross-encoder compute versus the strongest cheap baseline or generalization to shopping traffic. [Complete report](RESULTS.md), [full-cohort data](arguana.json) and [cross-encoder data](arguana-cross.json).

## Stronger baseline replay

On the same 256 ArguAna queries already scored with the two-way shortlist, fixed three-way RRF beats two-way by **3.09 points**. The previously promising cross-encoder blend at 20 pairs now gains **1.29 points** versus three-way RRF, with an interval crossing zero (−1.63 to +4.43). The 40-pair direct cross-encoder is **−4.56 points** versus three-way (−9.16 to approximately zero). We would not add the cross-encoder based on these results. The two-way shortlist and pair scores were held fixed for this baseline-only replay. [Matched benchmark audit](arguana-cross-budget-audit.json), reproducible with `python ranker_expansion.py --cache cache --datasets arguana --models e5 --cross --tag=-budget-audit`. A separate replay takes the shortlist directly from three-way RRF to test whether shortlist choice, rather than the scoring model alone, explains its limited gain.

Directly choosing the 40-item scored shortlist from **three-way** RRF did not materially change the recommendation. Blending the original rank with the 20- or 40-pair cross-encoder gained **+1.74** and **+1.89** points versus the intact three-way policy, respectively, but both intervals cross zero (−0.85 to +4.47 and −0.79 to +4.85). Standalone direct reranking of all 40 lost **5.09 points** (−9.60 to −0.46). [Direct three-way shortlist audit](arguana-cross-rrf3-head.json), reproducible with `--cross-head rrf3 --tag=-rrf3-head`.
