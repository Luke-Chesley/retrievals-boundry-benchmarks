# Weight Coding follow-up: direct BGE and E5 checkpoint edits

Inspired by Hou et al., [Weight Coding](https://arxiv.org/abs/2611.29613),
especially its normalization edits and cached forward evaluation.
This is a two-encoder public retrieval experiment, not a replication of
Pinterest's production architecture or online outcomes.

## Search protocol

- No gradients, adapters, or architecture changes. Modify only the existing
  scale and bias tensors of the final encoder LayerNorm on the query side.
  The document checkpoint, vectors, and ranking procedure stay unchanged.
- Use only non-test queries for fitting and selection. Fit the mean and
  missed-pair directions on a fit subset; choose the edit on a disjoint
  validation subset, averaging the two datasets equally.
- Search partial resets of gains to one and biases to zero, query mean
  subtraction, signed steering from missed-vs-incumbent pairs, and top
  gain/bias combinations. Require a validation gain of at least 0.1 pp
  SetGain@500 with no more than 0.5 pp validation nDCG@10 degradation,
  then maximize validation SetGain@500. Otherwise keep the original.
- Replay uses the pre-affine pooled activation (recovered from the
  baseline final activations). Both pooling choices commute with
  this channelwise affine transform. We also verified the entire test
  evaluation from ONNX checkpoints with the selected weights physically
  replaced. This second pass is not part of model selection.

## Held-out results from the serialized checkpoints

| Encoder | Edit | Dataset | Δ SetGain@500 | Δ Recall@500 | Δ nDCG@10 | Changed scalars |
|---|---|---|---:|---:|---:|---:|
| bge | margin_bias_0.2 | nfcorpus | +1.32 pp [+0.21 pp, +2.59 pp] | +1.42 pp | -0.20 pp | 384 |
| bge | margin_bias_0.2 | scifact | +1.00 pp [+0.00 pp, +2.33 pp] | +1.00 pp | -0.56 pp | 384 |
| bge | gain_reset_0.1 | nfcorpus | +0.08 pp [-0.07 pp, +0.23 pp] | +0.05 pp | +0.09 pp | 384 |
| bge | gain_reset_0.1 | scifact | +0.00 pp [+0.00 pp, +0.00 pp] | +0.00 pp | -0.01 pp | 384 |
| e5 | margin_bias_0.2 | nfcorpus | +1.63 pp [+0.32 pp, +3.07 pp] | +1.56 pp | -0.87 pp | 384 |
| e5 | margin_bias_0.2 | scifact | +0.67 pp [-1.00 pp, +2.67 pp] | +0.67 pp | -0.93 pp | 384 |
| e5 | gain_reset_0.1 | nfcorpus | -0.00 pp [-0.34 pp, +0.30 pp] | +0.01 pp | +0.08 pp | 384 |
| e5 | gain_reset_0.1 | scifact | +0.33 pp [+0.00 pp, +1.00 pp] | +0.33 pp | +0.30 pp | 384 |

Intervals are paired query-bootstrap estimates from the cached replay
and are shown for SetGain@500. The simple 10%-toward-one gain reset is an
a priori comparison, not chosen using test performance. The selected
bias rule uses a separately fitted direction per encoder; see the metrics JSON.

## Reproduce

~~~sh
python -m pip install -r requirements-weight-edit.txt
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python weight_edit.py --cache cache
OPENBLAS_NUM_THREADS=3 python weight_edit_downstream.py --cache cache
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python weight_edit_report.py --cache cache
~~~

Checkpoint binaries are generated locally from pinned public
models and are not vendored in Git. See [validation grid and tensor recipes](metrics.json)
and [full checkpoint replay verification](replay.json).

## Frozen downstream probe

The same frozen MiniLM scorer reranked each edited or frozen top-500 set.
This secondary diagnostic uses the cached query replay verified above;
it did not select the edits.

| Encoder | Selected edit | Dataset | Δ downstream nDCG@10 [95% CI] |
|---|---|---|---:|
| bge | margin_bias_0.2 | nfcorpus | +0.12 pp [-0.03 pp, +0.33 pp] |
| bge | margin_bias_0.2 | scifact | +0.06 pp [-0.25 pp, +0.42 pp] |
| e5 | margin_bias_0.2 | nfcorpus | -0.02 pp [-0.24 pp, +0.28 pp] |
| e5 | margin_bias_0.2 | scifact | -0.10 pp [-0.53 pp, +0.29 pp] |

[Frozen downstream metrics](downstream.json)
