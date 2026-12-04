# The trained retriever: from missed pairs to new retrieval

Unlike the fixed-pool experiment, **full retrieval** scores every corpus document again.
Only a query-side adapter for BGE or E5 is trained. This is not transformer fine-tuning.
The full-retrieval arms may change the first ten results and are not swap-capped.

## Full-corpus results

| Dataset | Base | Method | nDCG@10 | Pool recall@2,000 | Recall@500 | Δ SetGain@500 vs. frozen base [95% CI] | Δ SetGain@500 vs. global adapter [95% CI] | New top-500 docs/query from outside original 2,000 | Judged relevant recovered from outside original 2,000 (total) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| nfcorpus | bge | baseline | 33.18% | 80.77% | 47.04% | +0.00 pp [+0.00 pp, +0.00 pp] | — | 0.0 | 0 |
| nfcorpus | bge | boundary_gain | 17.31% | 74.77% | 38.55% | -8.69 pp [-11.38 pp, -5.89 pp] | -11.58 pp [-13.79 pp, -9.27 pp] | 189.7 | 644 |
| nfcorpus | bge | fixed-pool, tail-only | 33.18% | 80.77% | 48.04% | +0.95 pp [+0.13 pp, +2.02 pp] | — | 0.0 | 0 |
| nfcorpus | bge | boundary_uniform | 17.42% | 74.65% | 38.53% | -8.71 pp [-11.42 pp, -5.92 pp] | -11.60 pp [-13.81 pp, -9.30 pp] | 189.0 | 648 |
| nfcorpus | bge | global_pairwise | 31.60% | 82.41% | 50.05% | +2.89 pp [+1.25 pp, +4.67 pp] | — | 9.3 | 43 |
| nfcorpus | e5 | baseline | 32.15% | 80.26% | 45.08% | +0.00 pp [+0.00 pp, +0.00 pp] | — | 0.0 | 0 |
| nfcorpus | e5 | boundary_gain | 7.83% | 70.20% | 30.10% | -15.58 pp [-18.67 pp, -12.24 pp] | -13.94 pp [-16.25 pp, -11.55 pp] | 228.5 | 624 |
| nfcorpus | e5 | fixed-pool, tail-only | 32.15% | 80.26% | 45.66% | +0.53 pp [+0.10 pp, +1.01 pp] | — | 0.0 | 0 |
| nfcorpus | e5 | boundary_uniform | 7.78% | 70.28% | 29.96% | -15.72 pp [-18.83 pp, -12.41 pp] | -14.08 pp [-16.44 pp, -11.68 pp] | 228.8 | 625 |
| nfcorpus | e5 | global_pairwise | 22.97% | 78.71% | 43.71% | -1.64 pp [-4.04 pp, +0.92 pp] | — | 82.4 | 248 |
| scifact | bge | baseline | 68.03% | 100.00% | 98.00% | +0.00 pp [+0.00 pp, +0.00 pp] | — | 0.0 | 0 |
| scifact | bge | boundary_gain | 66.13% | 100.00% | 97.33% | -0.67 pp [-2.00 pp, +0.33 pp] | -1.00 pp [-2.33 pp, +0.33 pp] | 4.0 | 0 |
| scifact | bge | fixed-pool, tail-only | 68.03% | 100.00% | 98.33% | +0.33 pp [+0.00 pp, +1.00 pp] | — | 0.0 | 0 |
| scifact | bge | boundary_uniform | 66.13% | 100.00% | 97.33% | -0.67 pp [-2.00 pp, +0.33 pp] | -1.00 pp [-2.33 pp, +0.33 pp] | 4.0 | 0 |
| scifact | bge | global_pairwise | 67.86% | 100.00% | 98.33% | +0.33 pp [-0.67 pp, +1.33 pp] | — | 0.4 | 0 |
| scifact | e5 | baseline | 61.97% | 99.00% | 96.67% | +0.00 pp [+0.00 pp, +0.00 pp] | — | 0.0 | 0 |
| scifact | e5 | boundary_gain | 45.62% | 99.33% | 95.67% | -1.00 pp [-3.33 pp, +1.33 pp] | +1.00 pp [-1.50 pp, +3.50 pp] | 42.3 | 1 |
| scifact | e5 | fixed-pool, tail-only | 61.97% | 99.00% | 97.67% | +1.00 pp [+0.00 pp, +2.33 pp] | — | 0.0 | 0 |
| scifact | e5 | boundary_uniform | 45.62% | 99.33% | 95.67% | -1.00 pp [-3.33 pp, +1.33 pp] | +1.00 pp [-1.50 pp, +3.50 pp] | 42.3 | 1 |
| scifact | e5 | global_pairwise | 55.16% | 98.67% | 94.67% | -2.00 pp [-4.50 pp, +0.50 pp] | — | 125.9 | 0 |

The fixed-pool row is a bridge to the swap experiment: it keeps ranks 1–250
and permits at most 25 displacements from 251–500 using the trained adapter.
Its first-stage nDCG@10 is unchanged by construction. Full details, including
downstream MiniLM nDCG@10 and per-query scores, are in the result files.

## Training coverage

| Dataset / Base | Train queries | Test queries | Matched pairs per arm | Boundary train queries represented | Non-unit weights in graded arm |
|---|---:|---:|---:|---:|---:|
| nfcorpus/bge | 1,200 | 323 | 25,000 | 976 | 110 |
| nfcorpus/e5 | 1,200 | 323 | 25,000 | 998 | 101 |
| scifact/bge | 807 | 300 | 156 | 13 | 0 |
| scifact/e5 | 807 | 300 | 288 | 24 | 0 |

[Aggregate CSV](adapter_aggregate.csv) · [Per-query metrics](adapter_per_query.csv.gz) · [Training manifest](adapter_manifest.json)
