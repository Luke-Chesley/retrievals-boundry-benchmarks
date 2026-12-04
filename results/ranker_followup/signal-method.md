# Fit a query encoder to candidate swaps that a downstream ranker can use

The first stage remains pinned E5 with a frozen corpus index; the second stage
remains frozen MiniLM cosine rescoring exactly 500 documents. Each learned
patch changes only the last LayerNorm's 384 gains and 384 biases in the E5
query checkpoint. There is no new graph operator, query-time feature, label
lookup, candidate policy, or document re-encoding.

## Counterfactual supervision

For each fit query, freeze the original top 2,000. Mine each of the following
groups before fitting any edit:

- **All boundary:** judged positives from ranks 501–2,000 against the nearest
  unjudged documents still inside the top 500. No MiniLM score in this control.
- **Beneficial:** retain an incoming positive only when the exact 1-for-1 swap
  and MiniLM rescoring would improve judged nDCG@10. Weight its positive margin
  by the measured marginal improvement.
- **Harmful:** a high-MiniLM-scoring unjudged arrival can push a judged-good
  result off the visible list (or directly evict a judged-good retained
  document near the E5 boundary). Penalize such a crossing, weighted by the
  corresponding loss in nDCG@10. Zero grade means unjudged or judged irrelevant;
  these observations do not establish that every threat is actually irrelevant.
- **Soft top 100:** exact top-10 benefit was sparse, so compare a denser fallback:
  upweight candidate positives whose MiniLM scores would put them in an
  approximate top 100, with a logarithmic rank discount. No top-10 gain is assumed.

Optimize pair margins on normalized query embeddings, with shrinkage and
fixed scaling options. Compare exact benefit only, exact benefit + harm,
blends with broad boundary labels, harm only, the denser soft arm and its
blend, as well as frozen E5, the original direct bias edit, and the earlier
boundary distillation. Each dataset contributes equal total mass; within
each active arm, each query contributes equal mass. Hyperparameters are
selected only on the same calibration queries used elsewhere in this repo,
maximizing equal-dataset MiniLM nDCG@10 with no more than 0.25 points of SetGain
loss or 0.5 points of E5 nDCG@10 loss against frozen. A frozen no-op is available.
Arm-specific winners are diagnostic, not extra opportunities to choose on test.

Run:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python ranker_signal.py --cache cache --threads 2
python -m unittest discover -s tests -p test_ranker_signal.py
```

The JSON has validation deltas, per-arm support, the selected recipes,
and paired test intervals against frozen, earlier distillation, and the broad
boundary-matching control. Every reported nonfrozen candidate was materialized
as an ONNX checkpoint and rerun across the held-out queries. Test intervals
are nominal and do not adjust for repeated experiments on these same datasets.

## Outcome

| Fit supervision | NFCorpus queries (of 1,000) | SciFact queries (of 607) |
|---|---:|---:|
| Broad boundary positives | 858 | 15 |
| Exact beneficial swaps | 14 | 1 |
| Exact harmful swaps | 39 | 2 |
| Soft top-100 positives | 330 | 3 |

The target-aware winner from 75 variants (including controls) mixed broad,
exact beneficial and harmful pairs with relative weights 1:1:0.25. It changed
all 768 affine values. Real ONNX re-encoding agreed with cached replay within
2.4e-7 in both corpora.

| Held-out result | NFCorpus | SciFact |
|---|---:|---:|
| SetGain@500 vs frozen | +1.85 [+0.65, +3.22] | −1.00 [−2.67, +0.67] |
| E5 nDCG@10 vs frozen | +0.21 [−0.51, +0.99] | −0.35 [−2.14, +1.52] |
| MiniLM nDCG@10 vs frozen | +0.10 [−0.12, +0.38] | −0.20 [−0.98, +0.34] |
| MiniLM nDCG@10 vs prior distillation | +0.02 [−0.12, +0.15] | −0.06 [−0.91, +0.57] |
| MiniLM nDCG@10 vs broad boundary matching | +0.06 [−0.03, +0.15] | −0.30 [−1.06, +0.19] |

All values are percentage points with paired nominal bootstrap 95% intervals.
The original bias edit was the overall validation selection, but did not improve
MiniLM reliably on either test set. The exact benefit-plus-harm arm (without
broad labels) and the denser soft-rank fallback also did not yield reliable
MiniLM improvements. No tested variant demonstrates that targeting the
downstream signal improves final ranking here. See
[complete results and recipes](signal.json).
