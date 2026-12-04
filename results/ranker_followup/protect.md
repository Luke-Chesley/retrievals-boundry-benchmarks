# Explicitly preserving head scores during E5 boundary training

This isolates the effect of a score-gap penalty. All variants use the same
published E5 near-cutoff judged-list distillation loss and edit only the
existing final LayerNorm gain and bias. The document index is frozen.
The repair-only optimizer is identical except that it has no gap penalty.

- A **strong** query has frozen E5 nDCG@10 at least 0.80. A **boundary miss**
  has a judged positive at frozen ranks 501–2,000. These sets may overlap;
  the JSON also reports their intersection and the non-strong boundary misses.
- Protect all 45 cosine-score differences among the original top 10, or
  additionally protect the 30 gaps between an original top-10 item and one
  of frozen ranks 11, 15 and 20. Fit the penalty only on strong fit queries.
- Sweep six nonzero penalty strengths and three edit amplitudes for each mode.
  Validation picks in each arm independently maximize mean SetGain@500 on
  boundary misses, gated to at most 0.10 percentage points validation loss
  on strong-query first-stage nDCG@10 and all-query MiniLM nDCG@10. Validation
  gives each dataset equal weight. Frozen E5 is eligible if neither arm
  clears the rule. This is an engineering guardrail, not a noninferiority test.
- For interpretation, keep a repair-only checkpoint at the selected
  protected checkpoint's exact edit amplitude as a matched control, as well
  as the prior distillation and bias controls.
- Materialize each finalist as ONNX, re-encode all held-out test queries, and
  compare to the cached affine replay. Use paired bootstrap intervals per
  dataset and cohort. These previously examined test sets are exploratory
  across rounds; nominal intervals are not adjusted for multiplicity.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python ranker_protect.py --cache cache --threads 2
python -m unittest discover -s tests -p 'test_ranker_protect.py'
```

## Held-out checkpoint results

The validation selector picked the within-top-10 penalty (strength 1, edit
amplitude 0.75) and chose frozen for the unprotected arm. At that same
amplitude the unprotected edit was more disruptive on validation: strong
first-stage nDCG@10 changed −0.56 points versus −0.06 for the protected
edit. Validation choice did not guarantee the same guardrail on test.

All metric changes below are percentage points versus frozen E5.
Intervals are nominal 95% paired bootstrap intervals.

| Test set and cohort | Query count | SetGain@500 | First-stage nDCG@10 | MiniLM nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| NFCorpus all | 323 | +0.67 [−0.12, +1.54] | +0.39 [+0.00, +0.78] | +0.05 [−0.11, +0.28] |
| NFCorpus strong | 29 | +0.73 [−0.03, +1.82] | −0.04 [−1.07, +1.06] | 0.00 |
| NFCorpus boundary misses | 285 | +0.87 [+0.06, +1.90] | +0.43 [+0.01, +0.89] | −0.05 [−0.15, +0.04] |
| SciFact all | 300 | +0.67 [0.00, +1.67] | +1.04 [+0.14, +2.00] | −0.03 [−0.29, +0.18] |
| SciFact strong | 144 | 0.00 | −0.77 [−1.78, 0.00] | 0.00 |
| SciFact boundary misses | 7 | +28.57 [0.00, +71.43] | 0.00 | 0.00 |

The protected edit cut original-top-10 gap drift on strong queries by about
28% vs the same-amplitude unprotected edit. Strong-query top-10 item
survival rose from 89.7% to 91.4% on NFCorpus and from 85.6% to 89.4% on
SciFact. But strong SciFact nDCG@10 dropped by 0.77 points from frozen in
both arms, so preserving geometric score gaps did not ensure preservation
of judged relevance.

There was also an opportunity cost. Relative to the same-amplitude
unprotected edit, the protected edit lost 0.83 SetGain@500 points on the
full NFCorpus test set (−1.94 to −0.02). The prior distillation recipe
gained 2.60 points on the same test set but had larger head drift and lost
4.05 strong-query first-stage nDCG@10 points on SciFact. The protected and
same-amplitude unprotected edits each rescued two of the seven SciFact
boundary misses. Neither protected result produced a clear gain after
MiniLM. Stronger penalties could nearly freeze the ranking on validation
without a useful candidate-set gain: the strength-100 extended guard
preserved 99.7% of the strong top-10 items but changed boundary-miss
SetGain@500 by just +0.01 points at the same amplitude.

See [protect.json](protect.json) for exact recipes, validation grid,
checkpoint replay checks and all paired comparisons.

### Was it just a smaller edit?

At the same nominal amplitude the regularized edit was 16.2% smaller in
parameter L2 norm. As a post-hoc diagnostic, I physically replayed a version
of the unprotected edit shrunk to exactly the protected edit's norm. The
anchor still reduced strong head-gap drift by about 14% on each dataset and
improved strong top-10 item survival by 0.69 points (−0.70 to +2.41) on
NFCorpus and 1.46 points (+0.76 to +2.29) on SciFact. The NFCorpus candidate
penalty against this tighter comparison narrowed to −0.38 points (−1.16 to
+0.05), with no clear downstream advantage. This isolates some effect
beyond edit size in the ranking geometry, but not in judged relevance.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python ranker_protect.py --cache cache \
  --norm-check results/ranker_followup/protect.json \
  --out results/ranker_followup/protect-norm.json
```

[Full paired norm-control result](protect-norm.json).
