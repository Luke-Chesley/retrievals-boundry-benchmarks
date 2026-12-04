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
