# Quantization-aware direct weight training for product retrieval

This is a separate test from the [single-result edit track](../single_result_edit/README.md). Instead of making a narrow repair, learn a shared update to the existing final query LayerNorm scale and bias. Freeze product vectors and keep serving as a single dense dot product. There is no extra ranker or adapter.

## Protocol

- Compare ordinary continuous query training with straight-through row quantization inside training. Both use the same mined candidates, frozen quantized document vectors, fitting examples, optimizer, shortlist targets, and deployed score precision.
- The supervised list contains known Exact misses at ranks 501–2,000, Exact items already inside 500, and judged weaker items near the original cutoff. Unjudged pairs never enter the loss. Distill 65% from the original score ordering on each shortlist and 35% toward judged relevance.
- In the protection control, impose an additional loss when a judged Partial/Substitute already in the top 500 falls relative to the original cutoff product's score. That cutoff is a fixed training reference, not an exact guarantee of membership in the edited model. This penalty is the only major difference from the unprotected rerun.
- On full WANDS, 35 of 96 fit queries supplied both a judged Exact miss and a judged weaker comparator. Select on 32 validation queries by Exact recall@500 with no more than 0.25 points of Partial recall or judged nDCG@10 loss; include the unedited model. Re-encode the other 352 test queries with the chosen real ONNX checkpoints. The WANDS test set has been used for other benchmark rounds, but this edit family does not use its labels in fitting or selection.
- Report candidate-set Exact/Partial recall, judged nDCG@10 (gain 3 for Exact, 1 for Partial), mean known Irrelevant per top-500 list, and paired query-bootstrap intervals. Recall is averaged over all test queries, with zero for queries without a judged positive of the relevant grade.

The additional ESCI check uses distinct official train/test query splits and a shared sampled product catalog. ESCI Substitute remains separate from WANDS Partial; Complement is not counted as Exact or Substitute. This is not a full ESCI catalog or a serving A/B test.

## Reproduce

```sh
pip install -r requirements-weight-edit.txt -r requirements-semantic-relevance.txt
PYTHONPATH=. python experiments/quantized_weight_edit/run.py --cache cache --model bge --bits 6 --out experiments/quantized_weight_edit/wands-bge-6.json
PYTHONPATH=. python experiments/quantized_weight_edit/run.py --cache cache --model bge --bits 6 --partial-guard .5 --out experiments/quantized_weight_edit/wands-bge-6-protected.json
PYTHONPATH=. python experiments/quantized_weight_edit/run.py --cache cache --dataset esci --model e5 --bits 8 --partial-guard .5 --out experiments/quantized_weight_edit/esci-e5-8-protected.json
```

## WANDS result

Held-out changes in percentage points versus the frozen baseline; `Irrelevant Δ` is the mean number of judged Irrelevant candidates per query, not a percentage.

| Encoder/scorer | Protected Partial margins? | Training forward | Exact@500 Δ | Partial@500 Δ | nDCG@10 Δ | Irrelevant Δ |
|---|---|---|---:|---:|---:|---:|
| [BGE / 6 bits](wands-bge-6.json) | No | Float | +0.13 | −1.57 | +0.10 | −1.33 |
| BGE / 6 bits | No | Quantized | 0 (no edit selected) | 0 | 0 | 0 |
| [BGE / 6 bits](wands-bge-6-protected.json) | Yes | Float | +0.10 | −0.64 | +0.05 | −0.52 |
| BGE / 6 bits | Yes | Quantized | −0.27 | −1.95 | −0.12 | −1.72 |
| [E5 / 8 bits](wands-e5-8.json) | No | Float | −0.10 | −0.25 | +0.21 | +0.02 |
| E5 / 8 bits | No | Quantized | −0.10 | −0.25 | +0.24 | +0.02 |
| [E5 / 8 bits](wands-e5-8-protected.json) | Yes | Float | −0.01 | −1.10 | −0.17 | −0.80 |
| E5 / 8 bits | Yes | Quantized | −0.12 | −1.14 | −0.17 | −0.78 |

**Do not promote these edits on WANDS.** The Exact recall intervals cross zero for every nonzero edit, every nonzero edit changed candidate membership on all 352 test queries, and most edits lost more Partial recall than the validation guard allowed. The margin loss reduced Partial loss for float-trained BGE, but did not fix transfer and made the E5 tradeoff worse. The successful sparse, retrospectively mined one-result cases are not evidence that optimizing shared quantized weights improves retail retrieval broadly.
