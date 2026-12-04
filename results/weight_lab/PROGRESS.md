# Direct weight lab: experiment log

## Round 1: hypotheses and evaluation plan

The [first direct-edit experiment](../weight_edit/RESULTS.md) improved top-500
set quality on NFCorpus, but did not clearly improve downstream ranking.
This round keeps the document index frozen and edits existing query-encoder
parameters only. No added layers or serving-time reranking.

- Try breaking retrieval hubs by attenuating dominant channels or removing the
  mean of the most frequently retrieved false positives on fit queries.
- Try fitting localized margin repairs directly into LayerNorm affine
  parameters, including sparse edits that affect only a fraction of channels.
- Move the intervention earlier: edit the final feed-forward projection using
  individual neuron contributions and re-run the nonlinear normalization.
- Compare with the prior bias edit, the unedited encoder, and partial blends.
  Keep distinct candidate-set and downstream objectives; a top-500 gain does
  not imply that the first or second stage ranks its best documents higher.

Use fit queries for edit directions and validation queries for the sweep.
NFCorpus and SciFact test are reused for comparability, so treat their results as
exploratory across rounds. Reserve FiQA test as an untouched transfer check in
this iteration. Do not use it to select settings. Materialize selected recipes
as real ONNX checkpoints and verify their ranking metrics by re-encoding.

## Round 2: structured FFN edits

Fit a rank-2 or rank-8 edit to existing rows of the last FFN projection,
rather than just rescaling those rows. The fit objectives differ: boundary
crossings, head or downstream-relevant near misses, and a mixture. The
frozen MiniLM probe identifies which missed candidates could actually enter
its final top 10. The matrix product is folded into the original ONNX tensor.
Both rounds keep evaluation at exactly 500 candidates.

## Round 3: write judged-list distillation into LayerNorm

Optimize the existing LayerNorm scale and bias directly against judged
fit-only shortlists. Preserve part of the original encoder's distribution
as an anchor. Compare near-cutoff, hard head, and MiniLM-aware shortlists.
This round uses gradients, unlike the earlier weight-coding-style rounds;
it is a small direct fine-tune, not a new adapter.

## Reading the outcome

The selection rules use equal dataset weight. The set-quality selector
requires loss no greater than 0.5 points for first-stage nDCG@10 and 0.1
points for downstream nDCG@10 on validation. The downstream selector
allows at most 0.25 points loss in SetGain@500 and 0.5 in first-stage
nDCG@10. Scores equal to the frozen baseline are always available.
Family champions are diagnostics, not deployment picks. FiQA will check
the validation picks, earlier bias, and structured/distillation family
champions without choosing any settings on FiQA.

Diagnostics where labels are incomplete should not be read as proof that
unjudged candidates are irrelevant. A near-zero effect on the MiniLM
probe does not rule out effects under another ranker.

## NFCorpus and SciFact checkpoint results

- **E5:** Anchored distillation against near-cutoff judged shortlists was the
  validation-selected candidate-set edit. On NFCorpus, SetGain@500 rose
  **2.60 points** from frozen (nominal paired 95% CI +0.96 to +4.26),
  versus +1.63 for the original bias edit. First-stage nDCG@10 moved
  −0.37 points versus frozen, versus −0.87 for the original bias.
  On SciFact, SetGain@500 moved +1.00 points but was inconclusive.
- **BGE:** The validation-selected blend improved NFCorpus SetGain@500
  **1.09 points** over frozen (+0.28 to +2.05), not larger than the
  earlier bias edit. Distillation alone had +1.66 points on NFCorpus
  but missed the first-stage guardrail on validation.
- **Better first stage is not better final ranking:** The selected E5
  affine-plus-residual blend improved SciFact first-stage nDCG@10
  +1.29 points (+0.10 to +2.45), but its MiniLM result was −0.07.
  No validation-selected method demonstrated a clear MiniLM gain.
- **Negative results:** Scaling or ablating individual FFN neurons generally
  did not help candidate-set quality. Rank-constrained FFN matrix edits were
  weaker than the best affine/dense-bias edits and were not selected.

The full FiQA transfer check is still running. Its documents are encoded
with the same pinned models and query recipes are already fixed.

### Paired check against the previous edit

I re-encoded the held-out queries with the actual ONNX checkpoints, including
the projection and distillation family champions. The E5 distilled model's
NFCorpus SetGain@500 advantage over the original bias edit was **+0.97 points**
(−0.12 to +2.32), which is promising but not a clear win against that stronger
control. Its MiniLM nDCG@10 moved +0.10 points (+0.02 to +0.19) against the
original bias edit, but +0.08 (−0.13 to +0.38) against frozen. See the
[full paired results](against-prior.json) for both datasets, models,
and objectives.

### FiQA transfer, verified BGE checkpoint

All three BGE recipe families were replayed on **648 test queries** against all **57,638** documents, without using FiQA labels to choose the recipes. The original affine edit had essentially unchanged downstream ranking (+0.04 nDCG@10 points, nominal interval −0.004 to +0.11). The low-rank projection gained +0.06 recall@500 points and +0.02 downstream nDCG points, too small to change the recommendation. The prior direct edit lost **0.89 recall points**, while the pure boundary distillation lost **2.05 points** (−3.16 to −0.98) and its protected blend lost **0.98** (−1.87 to −0.19). Neither of the latter improved downstream nDCG reliably. These are untouched cross-domain diagnostics, not a new choice of weights. [Affine/dehub](bge-fiqa.json), [projection](projection/bge-fiqa.json), [distillation](distill/bge-fiqa.json). E5 is not included in this checkpoint; its full index is still being built.

### FiQA transfer, complete E5 checkpoint

E5 ran the same **648 official test queries** and full **57,638-document** corpus, with no choice of recipes based on FiQA. The validation-selected prior and affine/residual blend had **−0.06** and **+0.47** recall@500 points respectively, with nominal intervals crossing zero. The E5 low-rank projection gave **+0.36 recall points** (+0.06 to +0.77) but only **+0.01** downstream nDCG@10 points (−0.01 to +0.04). The selected anchored boundary distillation lost **0.65 recall points** and 0.13 downstream nDCG points, with intervals crossing zero. Thus neither BGE nor E5 shows a compelling downstream gain from the learned weight edits on this full-corpus transfer. This does not invalidate the NFCorpus gains; it limits how far those gains generalize. [Affine/residual](e5-fiqa.json), [projection](projection/e5-fiqa.json), [distillation](distill/e5-fiqa.json).

Paired against each model's original prior edit, BGE's validation-picked affine candidate set gained **1.31 recall@500 points** (+0.31 to +2.39), while downstream nDCG changed just **+0.09 points** (−0.02 to +0.23). The best E5 blend versus its prior gained **+0.53 recall points** (−0.58 to +1.60) with **+0.13 downstream nDCG points** (−0.08 to +0.35). These paired comparisons make the practical conclusion explicit: some BGE recipes improve candidate recall over the previous bias edit, but **no tested direct edit clearly improved the downstream ranker** on fresh FiQA. [Paired against prior](against-prior-fiqa.json).
