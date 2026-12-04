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
