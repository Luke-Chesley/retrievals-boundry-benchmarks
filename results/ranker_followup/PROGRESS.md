# Ranker-aware retrieval follow-up

The [direct weight lab](../weight_lab/PROGRESS.md) improved judged top-500
candidate quality, but not the fixed MiniLM downstream ranking. This follow-up
isolates three possibilities in parallel:

1. **Measure the ceiling.** Allow label-aware swaps from baseline ranks 501–2,000
   into the 500-document set and ask how much fixed MiniLM can gain. This is a
   hindsight bound, not a deployable system.
2. **Train for downstream-useful swaps.** Edit E5's existing LayerNorm weights
   using evidence about what the next ranker would surface or lose rather than
   treating all top-500 crossings alike.
3. **Protect already-good queries.** Train with an explicit first-stage top-10
   gap anchor, not only a broad distribution anchor. Compare to a matched
   objective without this protection.

No changes to document weights, query-time model architecture, or candidate
budget. Supervised recipes use fit/validation only for selection; NFCorpus and
SciFact test data are reused for diagnosis, not independent replication.
The previously started untouched FiQA transfer is a separate experiment.

## Why the original gain did not reach MiniLM

The original distilled E5 checkpoint changed the 500-document set on all
323 NFCorpus test queries. It added 551 judged-positive query/document
pairs (and removed 451), but **only one of those 551 new positive candidates
made MiniLM's final top 10**. On SciFact, none of the four new judged
positives made the final top 10. These are visibility counts, not a causal
credit assignment for any individual nDCG change. See [the audit](visibility.json).

## 1. Perfect swaps reveal a small ceiling if the first 250 are protected

At fixed 500 candidates, the exact hindsight search maximized MiniLM nDCG@10
with at most 10, 25, or 50 swaps from retrieval ranks 501–2,000 into positions
251–500. All three budgets reached the same measured ceiling:

| Dataset | BGE ceiling | E5 ceiling |
|---|---:|---:|
| NFCorpus | +0.77 pp | +0.46 pp |
| SciFact | +0.08 pp | +0.50 pp |

On NFCorpus, simply replacing low-grade tail items with high-grade items
improved SetGain@500 by 30.51 pp (BGE) and 31.95 pp (E5), but moved MiniLM
nDCG@10 only +0.15 and +0.16 pp.

There is more headroom in ranking the *existing* 500. A label-perfect
ranker over that set would add 34–45 pp across the four model/dataset pairs.
Unrestricted swaps can also show a large hindsight improvement (20–23 pp
at 25 swaps) by deleting documents MiniLM would put high, allowing existing
good candidates to surface. That is a different intervention from improving
the candidate tail, and access to the test labels makes neither an expected
deployable gain. See [all oracle controls and intervals](oracle.json).

## 2. Training on downstream-useful swaps ran into sparse signal

The fit miner found only 15 queries across both datasets where a judged
outside candidate could give a positive MiniLM nDCG@10 change in the
tested counterfactual, versus 873 queries with ordinary boundary pairs.
The validation-selected mixture combined ordinary pairs with verified
positive downstream changes and a penalty for displacing useful results.
It edited 768 existing E5 weights. It raised NFCorpus SetGain@500 by
1.85 pp, but MiniLM nDCG@10 moved +0.09 pp on NFCorpus and −0.20 pp on
SciFact, with both paired intervals crossing zero. The broader soft
MiniLM-top-100 proxy supplied more pairs but did not change the selected
recipe. See [pair mining and recipe details](signal-method.md) and
[paired results](signal.json).

## 3. Anchoring top-10 score gaps preserves more of the original head

The validation-selected E5 edit anchored the original head gaps on
strong fit queries. On held-out strong queries, gap distortion was about
28% lower than the same-strength edit without the anchor. Top-10
retention rose from 89.7% to 91.4% on NFCorpus and from 85.6% to 89.4%
on SciFact. However, the strong SciFact cohort still lost 0.77 points of
first-stage nDCG@10 versus frozen E5. Across all queries the anchored
edit gained +0.39/+1.04 first-stage points (NFCorpus/SciFact), without a
clear MiniLM lift. It also gave up 0.83 points of NFCorpus SetGain@500
versus the same-strength unprotected edit. This is a measurable control
on rank churn, not a general no-regression guarantee. At equal parameter
edit norm, the explicit anchor still reduced gap drift by about 14%; a
smaller edit explained some but not all of the original difference. See
[methods and cohort comparisons](protect.md).

## A practical reranker check: score only the same 500

The oracle code first tried label-free BM25 + MiniLM fusion with component
ranks calculated over 2,000. I also tested the cheaper policy that calculates
both ranks **within only the same 500 documents already served**. The
equal-weight fusion simply adds `1/(60 + MiniLM rank)` and
`1/(60 + BM25 rank)`. No settings were fitted; every candidate stays the same.

| Dataset | BGE: fusion vs MiniLM | E5: fusion vs MiniLM |
|---|---:|---:|
| NFCorpus | +1.80 pp [+0.44, +3.23] | +1.40 pp [+0.11, +2.84] |
| SciFact | +5.38 pp [+2.68, +8.05] | +5.18 pp [+2.43, +7.86] |

The previous direct E5 edit added only −0.12 pp on NFCorpus and +0.45 pp on
SciFact once fusion was in place. The main gain came from changing the
ranker. Lexical-only controls and paired intervals are in [fusion.json](fusion.json).
These are repeated benchmark test sets, not a new dataset or online result.


## Mixing the two weight edits did not help

I interpolated the selected E5 LayerNorm tensors at 25%, 50%, and 75%
downstream-signal weight, with the same validation guardrails and no
test-set tuning. All three mixtures had worse validation MiniLM nDCG@10
than the frozen model; the pure head-anchored edit was selected and
replayed through ONNX. See [interpolation results](blend.json).

The next candidate for a fresh benchmark is ranker fusion on the original
500, not a more elaborate tail edit. The size of the label-perfect
reranking gap is a diagnostic, not a forecast for fusion or another ranker.
