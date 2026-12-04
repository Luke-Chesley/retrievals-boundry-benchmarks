# Measured results

These are held-out, macro-averaged query metrics. Deltas and 95% paired query-bootstrap
intervals are relative to the same first-stage retriever. The 25-swap cap is the
main comparison; 10 and 50 are sensitivity checks, not selected on test.

## First-stage retrieval baselines

| Dataset | Retriever | nDCG@10 | nDCG@500 | Recall@500 | SetGain@500 | Pool recall@2,000 |
|---|---|---:|---:|---:|---:|---:|
| nfcorpus | bge | 33.18% | 34.62% | 47.04% | 48.88% | 80.77% |
| nfcorpus | bm25 | 30.81% | 29.60% | 35.33% | 37.28% | 65.14% |
| nfcorpus | e5 | 32.15% | 33.74% | 45.08% | 47.01% | 80.26% |
| nfcorpus | minilm | 31.55% | 34.73% | 49.00% | 50.86% | 80.55% |
| scifact | bge | 68.03% | 71.72% | 98.00% | 98.00% | 100.00% |
| scifact | bm25 | 66.17% | 69.14% | 94.39% | 94.39% | 98.50% |
| scifact | e5 | 61.97% | 66.29% | 96.67% | 96.67% | 99.00% |
| scifact | minilm | 62.39% | 66.43% | 98.33% | 98.33% | 99.33% |

## Top-500 intervention: 25-swap cap

| Dataset | Base | Method | Mean swaps | Δ Recall@500 [95% CI] | Δ SetGain@500 [95% CI] | Δ downstream nDCG@10 [95% CI] |
|---|---|---|---:|---:|---:|---:|
| nfcorpus | bge | boundary_gain | 25.0 | -5.69 pp [-6.82 pp, -4.66 pp] | -6.19 pp [-7.36 pp, -5.07 pp] | -0.57 pp [-1.30 pp, +0.26 pp] |
| nfcorpus | bge | boundary_gain_tail | 25.0 | -0.62 pp [-0.93 pp, -0.32 pp] | -0.55 pp [-0.90 pp, -0.24 pp] | +0.10 pp [+0.03 pp, +0.20 pp] |
| nfcorpus | bge | boundary_uniform | 25.0 | -5.68 pp [-6.81 pp, -4.66 pp] | -6.18 pp [-7.35 pp, -5.06 pp] | -0.57 pp [-1.30 pp, +0.26 pp] |
| nfcorpus | bge | full_rerank_boundary_gain | — | -38.61 pp [-42.15 pp, -34.79 pp] | -40.59 pp [-44.21 pp, -36.73 pp] | -29.98 pp [-33.13 pp, -26.76 pp] |
| nfcorpus | bge | global_pairwise | 25.0 | +1.37 pp [+0.60 pp, +2.24 pp] | +1.35 pp [+0.58 pp, +2.24 pp] | +0.04 pp [-0.07 pp, +0.20 pp] |
| nfcorpus | bge | oracle_labels | 8.4 | +31.47 pp [+28.96 pp, +34.25 pp] | +30.51 pp [+28.01 pp, +33.23 pp] | +0.15 pp [+0.01 pp, +0.36 pp] |
| nfcorpus | bm25 | boundary_gain | 25.0 | -2.45 pp [-3.87 pp, -1.12 pp] | -2.84 pp [-4.32 pp, -1.42 pp] | +0.01 pp [-1.11 pp, +1.21 pp] |
| nfcorpus | bm25 | boundary_gain_tail | 25.0 | +1.87 pp [+1.08 pp, +2.79 pp] | +1.95 pp [+1.13 pp, +2.88 pp] | +0.47 pp [-0.35 pp, +1.38 pp] |
| nfcorpus | bm25 | boundary_uniform | 25.0 | -2.44 pp [-3.87 pp, -1.12 pp] | -2.84 pp [-4.30 pp, -1.42 pp] | +0.03 pp [-1.08 pp, +1.23 pp] |
| nfcorpus | bm25 | full_rerank_boundary_gain | — | -22.44 pp [-26.84 pp, -18.05 pp] | -24.40 pp [-29.00 pp, -19.77 pp] | -23.95 pp [-27.55 pp, -20.50 pp] |
| nfcorpus | bm25 | global_pairwise | 25.0 | +3.64 pp [+2.86 pp, +4.53 pp] | +3.71 pp [+2.94 pp, +4.58 pp] | +0.55 pp [-0.29 pp, +1.43 pp] |
| nfcorpus | bm25 | oracle_labels | 8.4 | +26.07 pp [+23.31 pp, +29.01 pp] | +25.02 pp [+22.25 pp, +27.91 pp] | +2.53 pp [+1.65 pp, +3.53 pp] |
| scifact | bge | boundary_gain | 25.0 | -5.84 pp [-8.34 pp, -3.46 pp] | -5.84 pp [-8.34 pp, -3.46 pp] | +0.91 pp [-0.02 pp, +1.88 pp] |
| scifact | bge | boundary_gain_tail | 25.0 | +0.00 pp [+0.00 pp, +0.00 pp] | +0.00 pp [+0.00 pp, +0.00 pp] | -0.01 pp [-0.04 pp, +0.00 pp] |
| scifact | bge | boundary_uniform | 25.0 | -5.84 pp [-8.34 pp, -3.46 pp] | -5.84 pp [-8.34 pp, -3.46 pp] | +0.91 pp [-0.02 pp, +1.88 pp] |
| scifact | bge | full_rerank_boundary_gain | — | -96.67 pp [-99.00 pp, -93.67 pp] | -96.67 pp [-99.00 pp, -93.67 pp] | -62.00 pp [-66.71 pp, -57.21 pp] |
| scifact | bge | global_pairwise | 25.0 | +1.00 pp [+0.00 pp, +2.33 pp] | +1.00 pp [+0.00 pp, +2.33 pp] | -0.10 pp [-0.29 pp, +0.00 pp] |
| scifact | bge | oracle_labels | 0.0 | +2.00 pp [+0.67 pp, +3.67 pp] | +2.00 pp [+0.67 pp, +3.67 pp] | +0.00 pp [+0.00 pp, +0.00 pp] |
| scifact | bm25 | boundary_gain | 25.0 | +0.11 pp [-1.78 pp, +1.89 pp] | +0.11 pp [-1.78 pp, +1.89 pp] | -0.07 pp [-1.15 pp, +1.05 pp] |
| scifact | bm25 | boundary_gain_tail | 25.0 | +1.44 pp [+0.33 pp, +2.89 pp] | +1.44 pp [+0.33 pp, +2.89 pp] | -0.06 pp [-0.67 pp, +0.83 pp] |
| scifact | bm25 | boundary_uniform | 25.0 | +0.11 pp [-1.78 pp, +1.89 pp] | +0.11 pp [-1.78 pp, +1.89 pp] | -0.07 pp [-1.15 pp, +1.05 pp] |
| scifact | bm25 | full_rerank_boundary_gain | — | -88.69 pp [-93.00 pp, -83.94 pp] | -88.69 pp [-93.00 pp, -83.94 pp] | -60.10 pp [-64.91 pp, -54.86 pp] |
| scifact | bm25 | global_pairwise | 25.0 | +2.78 pp [+1.11 pp, +4.78 pp] | +2.78 pp [+1.11 pp, +4.78 pp] | +0.17 pp [-0.67 pp, +1.20 pp] |
| scifact | bm25 | oracle_labels | 0.0 | +4.11 pp [+2.11 pp, +6.56 pp] | +4.11 pp [+2.11 pp, +6.56 pp] | +0.82 pp [+0.06 pp, +1.82 pp] |

Full rerank is not swap-capped or head-protected. The label oracle is not deployable;
it uses the held-out qrels and is only a headroom diagnostic.

## Does boundary-aware training beat ordinary pairwise training?

Same retriever, swap policy and cap (25); difference in SetGain@500 on identical queries.

| Dataset | Base | Contrast | Difference [paired 95% CI] |
|---|---|---|---:|
| nfcorpus | bm25 | boundary_gain vs. global_pairwise | -6.56 pp [-7.88 pp, -5.29 pp] |
| nfcorpus | bm25 | boundary_gain vs. boundary_uniform | -0.01 pp [-0.03 pp, +0.01 pp] |
| nfcorpus | bm25 | boundary_gain_tail vs. boundary_gain | +4.79 pp [+3.67 pp, +6.10 pp] |
| nfcorpus | bge | boundary_gain vs. global_pairwise | -7.54 pp [-8.95 pp, -6.23 pp] |
| nfcorpus | bge | boundary_gain vs. boundary_uniform | -0.01 pp [-0.03 pp, +0.00 pp] |
| nfcorpus | bge | boundary_gain_tail vs. boundary_gain | +5.63 pp [+4.55 pp, +6.80 pp] |
| scifact | bm25 | boundary_gain vs. global_pairwise | -2.67 pp [-4.67 pp, -1.00 pp] |
| scifact | bm25 | boundary_gain vs. boundary_uniform | +0.00 pp [+0.00 pp, +0.00 pp] |
| scifact | bm25 | boundary_gain_tail vs. boundary_gain | +1.33 pp [+0.33 pp, +2.67 pp] |
| scifact | bge | boundary_gain vs. global_pairwise | -6.84 pp [-9.68 pp, -4.33 pp] |
| scifact | bge | boundary_gain vs. boundary_uniform | +0.00 pp [+0.00 pp, +0.00 pp] |
| scifact | bge | boundary_gain_tail vs. boundary_gain | +5.84 pp [+3.46 pp, +8.34 pp] |

The tail-only contrast changes the allowed eviction slots, not the model.

![SetGain delta by swap cap](swap-budget.svg)

## How to read this

- The protected first 10 are unchanged by construction, so their first-stage nDCG@10
  cannot independently validate the swap. Downstream nDCG@10 instead scores each new
  candidate set with the same frozen MiniLM scorer.
- Pairwise confidence intervals resample queries, not documents. They are descriptive
  and are not adjusted for multiple comparisons.
- Inspect promotion/eviction counts and unjudged fractions in the aggregate CSV before
  treating a measured difference as a change in real relevance.

See [aggregate.csv](aggregate.csv) for all caps,
[manifest.json](manifest.json) for run settings, and
[per_query.csv.gz](per_query.csv.gz) for per-query metrics.

## Diagnostic: the base-score shortcut

A boundary-mined positive always has a worse original base rank than its paired
negative. If the scorer also sees that base rank, it can fit the sampling rule
rather than relevance. The coefficients on the base features help diagnose this;
the rank feature increases for better original ranks.

| Dataset | Base | Global score coefficient | Boundary-gain score coefficient | Global rank coefficient | Boundary-gain rank coefficient |
|---|---|---:|---:|---:|---:|
| nfcorpus | bm25 | +0.417 | -0.721 | -0.253 | -2.596 |
| nfcorpus | bge | +0.163 | -1.743 | +0.189 | -1.794 |
| scifact | bm25 | +0.306 | -1.024 | +0.240 | -1.477 |
| scifact | bge | +0.399 | -1.622 | +0.467 | -1.550 |

This is a feature-design failure mode, not evidence that missed pairs can never help.
The separate query-adapter experiment does not see the original rank as an input.

[See the full-corpus retriever training comparison](ADAPTER_RESULTS.md).
