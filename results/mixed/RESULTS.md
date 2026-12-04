# Ordinary and missed pair mixtures

Same corpus, frozen encoders, train/test queries, query-adapter architecture,
optimizer settings, and candidate budget as the first experiment. Ratios
are explicitly reserved shares of boundary-mined pairs; unrestricted ordinary
mining can already produce some crossing pairs. A chosen pair never appears
twice in the same training run.

Reproduced **4,984** frozen/original per-query control rows at the original seed.

~~~sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python mixed_adapter.py --cache cache
python mixed_report.py
~~~

Deltas are percentage points. First average each query across three training
seeds, then paired-bootstrap queries for 95% intervals. These are exploratory
comparisons on the same test sets, without multiple-test adjustment or
independent confirmation of any best-looking ratio.

## Full-corpus re-retrieval

| Dataset | Encoder | Explicit missed share | SetGain@500 | Δ vs. frozen [95% CI] | Δ vs. ordinary under same policy [95% CI] | Δ first-stage nDCG@10 vs. frozen |
|---|---|---:|---:|---:|---:|---:|
| nfcorpus | bge | 0% | 51.83% | +2.96 [+1.51, +4.55] | +0.00 [+0.00, +0.00] | -1.84 |
| nfcorpus | bge | 10% | 51.51% | +2.64 [+0.99, +4.51] | -0.32 [-0.94, +0.30] | -2.36 |
| nfcorpus | bge | 25% | 50.67% | +1.80 [-0.28, +3.92] | -1.16 [-2.26, +0.01] | -3.89 |
| nfcorpus | bge | 50% | 47.87% | -1.00 [-3.29, +1.29] | -3.96 [-5.44, -2.47] | -6.74 |
| nfcorpus | bge | 100% | 40.64% | -8.23 [-10.84, -5.45] | -11.19 [-13.18, -9.14] | -15.58 |
| nfcorpus | e5 | 0% | 45.82% | -1.20 [-3.53, +1.33] | +0.00 [+0.00, +0.00] | -8.37 |
| nfcorpus | e5 | 10% | 45.44% | -1.57 [-4.09, +1.08] | -0.38 [-1.15, +0.49] | -8.55 |
| nfcorpus | e5 | 25% | 42.37% | -4.64 [-7.23, -1.90] | -3.44 [-4.63, -2.38] | -11.59 |
| nfcorpus | e5 | 50% | 38.73% | -8.28 [-11.05, -5.38] | -7.08 [-8.70, -5.52] | -16.27 |
| nfcorpus | e5 | 100% | 31.44% | -15.57 [-18.56, -12.32] | -14.38 [-16.56, -12.19] | -24.07 |
| scifact | bge | 0% | 97.94% | -0.06 [-1.11, +1.22] | +0.00 [+0.00, +0.00] | -1.24 |
| scifact | bge | 10% | 98.00% | -0.00 [-0.89, +1.00] | +0.06 [-0.94, +1.00] | -0.98 |
| scifact | bge | 25% | 97.94% | -0.06 [-0.89, +0.89] | +0.00 [-0.78, +0.78] | -1.19 |
| scifact | bge | 50% | 97.50% | -0.50 [-1.56, +0.50] | -0.44 [-1.50, +0.50] | -1.32 |
| scifact | bge | 100% | 97.61% | -0.39 [-1.44, +0.56] | -0.33 [-1.61, +0.83] | -1.82 |
| scifact | e5 | 0% | 95.06% | -1.61 [-3.61, +0.61] | +0.00 [+0.00, +0.00] | -5.02 |
| scifact | e5 | 10% | 95.53% | -1.13 [-3.17, +0.98] | +0.48 [-0.58, +1.61] | -5.87 |
| scifact | e5 | 25% | 96.28% | -0.39 [-2.17, +1.61] | +1.22 [+0.28, +2.17] | -6.58 |
| scifact | e5 | 50% | 95.11% | -1.56 [-3.78, +0.67] | +0.06 [-1.44, +1.50] | -9.80 |
| scifact | e5 | 100% | 94.44% | -2.22 [-4.78, +0.11] | -0.61 [-2.89, +1.50] | -16.97 |

## Fixed pool, at most 25 tail swaps

| Dataset | Encoder | Explicit missed share | SetGain@500 | Δ vs. frozen [95% CI] | Δ vs. ordinary under same policy [95% CI] | Δ first-stage nDCG@10 vs. frozen |
|---|---|---:|---:|---:|---:|---:|
| nfcorpus | bge | 0% | 50.01% | +1.13 [+0.30, +2.13] | +0.00 [+0.00, +0.00] | +0.00 |
| nfcorpus | bge | 10% | 49.92% | +1.04 [+0.20, +2.10] | -0.09 [-0.30, +0.11] | +0.00 |
| nfcorpus | bge | 25% | 49.82% | +0.95 [+0.10, +2.03] | -0.19 [-0.44, +0.04] | +0.00 |
| nfcorpus | bge | 50% | 49.85% | +0.97 [+0.14, +2.03] | -0.16 [-0.46, +0.13] | +0.00 |
| nfcorpus | bge | 100% | 49.80% | +0.93 [+0.12, +1.98] | -0.21 [-0.58, +0.16] | +0.00 |
| nfcorpus | e5 | 0% | 47.68% | +0.67 [+0.21, +1.15] | +0.00 [+0.00, +0.00] | +0.00 |
| nfcorpus | e5 | 10% | 47.70% | +0.69 [+0.20, +1.20] | +0.03 [-0.16, +0.21] | +0.00 |
| nfcorpus | e5 | 25% | 47.60% | +0.59 [+0.08, +1.13] | -0.08 [-0.32, +0.17] | +0.00 |
| nfcorpus | e5 | 50% | 47.66% | +0.65 [+0.18, +1.17] | -0.01 [-0.25, +0.22] | +0.00 |
| nfcorpus | e5 | 100% | 47.54% | +0.53 [+0.09, +1.02] | -0.14 [-0.47, +0.19] | +0.00 |
| scifact | bge | 0% | 98.44% | +0.44 [+0.00, +1.11] | +0.00 [+0.00, +0.00] | -0.00 |
| scifact | bge | 10% | 98.33% | +0.33 [+0.00, +0.89] | -0.11 [-0.33, +0.00] | -0.00 |
| scifact | bge | 25% | 98.11% | +0.11 [-0.33, +0.67] | -0.33 [-0.89, +0.00] | -0.00 |
| scifact | bge | 50% | 98.33% | +0.33 [+0.00, +1.00] | -0.11 [-0.67, +0.33] | -0.00 |
| scifact | bge | 100% | 98.33% | +0.33 [+0.00, +1.00] | -0.11 [-0.67, +0.33] | -0.00 |
| scifact | e5 | 0% | 97.44% | +0.78 [+0.00, +1.78] | +0.00 [+0.00, +0.00] | -0.00 |
| scifact | e5 | 10% | 97.44% | +0.78 [+0.00, +1.67] | -0.00 [-0.56, +0.44] | -0.00 |
| scifact | e5 | 25% | 97.00% | +0.33 [+0.00, +0.78] | -0.44 [-1.11, +0.00] | -0.00 |
| scifact | e5 | 50% | 97.33% | +0.67 [-0.11, +1.78] | -0.11 [-0.56, +0.44] | -0.00 |
| scifact | e5 | 100% | 97.56% | +0.89 [+0.00, +2.00] | +0.11 [-0.44, +0.89] | -0.00 |

Tail swaps leave ranks 1–250 fixed, so first-stage nDCG@10 cannot change.
The aggregate CSV also includes the frozen MiniLM downstream probe,
Recall@500, nDCG@500, and the per-seed contrasts.

## Matched pair budgets

| Dataset / encoder | Pairs per arm by seed | Realized crossing share at 0% / 10% / 25% / 50% / 100% (seed mean) |
|---|---|---|
| nfcorpus/bge | 25000, 25000, 25000 | 5.7% / 15.1% / 29.2% / 52.8% / 100.0% |
| nfcorpus/e5 | 25000, 25000, 25000 | 5.9% / 15.3% / 29.4% / 52.9% / 100.0% |
| scifact/bge | 156, 156, 156 | 0.2% / 10.5% / 25.0% / 50.0% / 100.0% |
| scifact/e5 | 288, 288, 288 | 0.2% / 10.3% / 25.2% / 50.2% / 100.0% |

[Aggregate metrics](aggregate.csv) · [Per-query results](per_query.csv.gz) · [Run manifest](manifest.json)
