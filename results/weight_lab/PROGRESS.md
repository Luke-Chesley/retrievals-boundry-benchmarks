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
