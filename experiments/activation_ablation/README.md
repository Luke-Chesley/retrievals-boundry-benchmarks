# What activates on a query–item pair, and what changes if it is removed?

A reproducible causal ablation track on the pinned public MiniLM-L6 cross-encoder, separate from the retrieval benchmarks. Use **activation traces** to propose a mechanism, then physically change the ONNX graph or quantized weights to test it. Large or class-correlated activations are not evidence that a component is necessary for or specific to semantic relevance.

## Results so far

**Final classifier weights.** Fit-only selection identified the 24 pooler channels with the largest absolute contributions to the average same-query acceptable-versus-complement contrast. That overlapped **23 of 24** with simply ranking static classifier weight magnitude. Setting those exact quantized entries to the original zero point changed held-out nDCG@10 by **+0.007 points** on 400 ESCI queries and did not change the complement pass rate. Same-size weight-band controls moved ranking by approximately +0.007 to +0.031 points. Physical ONNX replay on authored examples confirms the integer simulator. The observed signals are real, but this did not find distinctive, necessary classifier weights. [Per-mask data and six authored example traces](classifier.json).

**Block and sublayer bypass.** Remove a whole block's contribution using its original residual input, or remove only attention or FFN output from the residual addition while preserving normalization. In an initial 32-validation/32-test query pilot, skipping block 0, 2, or 5 changed nDCG@10 by −0.55, −0.72, and +0.59 points; all paired intervals include zero. Skipping block 5 attention reduced the synthetic correct-variant score margin from **3.62 to 1.93 logits** without changing any of the 16 ordering decisions. The pilot is too small to determine whether this is a model-wide effect or safe pruning. Bypassing is a functional deletion; it is not an artifact size, throughput, or energy benchmark. [Physical bypass results](structure.json).

**Activation patching.** On 64 authored minimal contrasts, replace only the per-pair CLS vector at layers 0, 2, or 5, leaving every other token state from the original forward pass. Self-patching reproduces the original logits with zero observed error. Swapping the correct and wrong variants' CLS at layers 0 or 2 did not flip any decisions; swapping at layer 5 flipped **64/64**, and unrelated-donor vectors also flipped **64/64**. The final scalar reads that vector, so this is a useful causal sanity check, **not** discovery of a relevance-specific circuit. Early CLS-only patches leave token-level evidence intact. [Patch results](patch.json).

## Reproduce

Use the repository's semantic verifier dependencies and run from the repo root:

```sh
python experiments/activation_ablation/run.py --cache cache --out experiments/activation_ablation/classifier.json
python experiments/activation_ablation/run.py --cache cache --mode structure --structure-queries 32 --out experiments/activation_ablation/structure.json
python experiments/activation_ablation/patch.py --cache cache
```

Layers are zero-indexed. No protected or employer data, real ESCI rows, model weights, or activation caches are checked into the repo. The visible examples are authored counterfactuals. Next: compare equal-size attention-head/FFN masks with static-norm and matched-random controls; replay effects on fresh queries and distinguish broad score degradation from changes specifically to complements and wrong variants.

## Localizing the variant signal to specific tokens

We also swapped **one contextual token vector**, rather than the whole CLS readout. Each synthetic pair differs in one number in the item, or one number in the query with the item fixed. The unchanged-token swap is a same-shape contextual control. All six layers were tested; swapping a token into itself reproduces the original logits.

| Patch after layer | Item token: correct-above-wrong, shopping / support | Query token: correct-above-wrong, shopping / support |
|---|---:|---:|
| No patch | 32/32 / 32/32 | 32/32 / 32/32 |
| 0 | 0/32 / 0/32 | 0/32 / 0/32 |
| 1 | 0/32 / 0/32 | 1/32 / 0/32 |
| 2 | 25/32 / 32/32 | 10/32 / 1/32 |
| 3 | 32/32 / 32/32 | 1/32 / 0/32 |
| 4 | 32/32 / 32/32 | 0/32 / 0/32 |
| 5 | 32/32 / 32/32 | 32/32 / 32/32 |

This asymmetry is consistent with the item-side identifier's information being distributed into other token states earlier on these templates, while the query-side identifier remains causally actionable into the final block. A patch may alter a contextual feature with more than just the number's identity. The experiment does **not** establish a universal query/item circuit. [Item patch](token-patch.json), [query patch](query-token-patch.json).

### Natural contrasts

Search the **next 1,000 ESCI queries**, not authored prompts, for two judged titles that differ in a single item token under the model tokenizer. Use at most one pair per query and contrast stratum. This found just 11 Exact-vs-Complement/Irrelevant contrasts, 5 if restricted to numeric-token changes. For the 11 any-token cases, swapping the changed token after layer 0 moved the average Exact-minus-bad gap from **+0.86 to −0.86 logits**, while an adjacent unchanged-token swap left it at **+0.82**. The paired nominal interval on the −1.72 change was −3.19 to −0.32. In the five numeric-only cases the layer-0 direction was similar but the interval crossed zero. The novelty is a causal replication beyond templates on a tiny matched slice, not a population estimate over all queries or evidence of a dedicated neuron. [All aligned tokens](natural-any-token.json), [numeric only](natural-token.json).

### Finer physical masks and larger block replay

Using fit activations in 32 ESCI queries (9 with acceptable/complement contrast), the final block's two highest-contrast attention heads were **7 and 1**, also top by raw activation. Zero their outgoing projection rows, keeping the float equivalent of all other weights and the dynamic activation quantizer unchanged. They reduce synthetic variant separation **3.62 → 2.48 logits**; two equal-row norm-band controls **increase** it to 3.97 and 4.16 in this pilot. On the 32-query natural slice the corresponding ranking change was **+0.20 points** (−1.32 to +1.72), so the visible synthetic effect is not established as a broad quality effect. Masking the top 64 contrast FFN units gave a small nominal positive ranking delta, **+0.39** points (+0.03 to +1.05), among multiple exploratory masks. [Subspace results](subspace.json). No safe-pruning claim follows.

The intact and bypassed models were also replayed on **96 disjoint ESCI test queries**. Removing the last attention residual or whole last block changed nDCG@10 by **+0.75** (−0.56 to +2.22) and **+0.95** (−0.42 to +2.47) points, respectively. These intervals still cross zero and do not counter the effect on variant margins. [96-query structural replay](structure-fresh.json).

```sh
python experiments/activation_ablation/token_patch.py --cache cache
python experiments/activation_ablation/token_patch.py --cache cache --side query --out experiments/activation_ablation/query-token-patch.json
python experiments/activation_ablation/natural_token.py --cache cache
python experiments/activation_ablation/natural_token.py --cache cache --token-mode single --out experiments/activation_ablation/natural-any-token.json
python experiments/activation_ablation/subspace.py --cache cache
python experiments/activation_ablation/run.py --cache cache --mode structure --offset 650 --structure-queries 96 --out experiments/activation_ablation/structure-fresh.json
```

## From an activation to a specific attention edge

A stricter replication kept the original head and neuron masks fixed and used 96 queries from a disjoint ESCI window. Masking the 64 selected FFN neurons went from **+0.39** ranking points in the pilot to **−0.20** (−0.42 to −0.02). Masking heads 7 and 1 also showed no clear broad gain, **−0.39** (−1.29 to +0.34). This is why we test causal effects separately from whether an edit is worth shipping. [Fixed-mask replication](subspace-fresh.json).

In the authored contrasts, the layer-4 query-number swap changed the score gap by **−5.27** shopping logits and **−3.83** support logits. Masking last-block heads 7 and 1 reduced the magnitude of that causal change to **3.21** and **2.30** logits. The signal is attenuated, not gone. Static/norm-matched head masks did not show the same degree of attenuation. [Head-mediation test](head-mediation.json).

For a more specific intervention, block only the last block’s CLS-to-number attention edge in the selected heads, **before Softmax**. The shopping/support margins fall **3.55 → 2.17** and **2.86 → 1.88** when the **query** number edge is removed in heads 7 and 1. Blocking the corresponding **item** edge yields almost no change (3.54 and 2.86). Blocking all 12 heads’ edges to the query number yields 1.21 and 1.13. Blocking a nearby unchanged query token does not produce this drop. An empty intervention reproduces the original graph. This directly implicates these attention paths on the synthetic tasks, not a unique universal mechanism; other positions and heads can carry the feature. [Edge intervention](attention-edges.json).

## Dense retriever: test the candidate set, not just the pair score

Ablate **32 of 384** final E5 directions using Exact-versus-Irrelevant contrast fit on WANDS validation queries, and retrieve from the entire 42,994-product index on 352 held-out queries. Relative to frozen E5, zeroing the channels on the **query side only** preserves **66.40%** of the original 500 candidates on average and loses **3.74 Exact recall points** (−4.83 to −2.69). Perturbing the document coordinates and renormalizing gives **87.89%** overlap and **−0.22** points (−0.70 to +0.35). Document-only and both-side rankings are algebraically identical for the same zero mask under cosine: the removed query coordinates already contribute zero, and the surviving query norm just rescales all document scores for that query. A physical ONNX channel mask agrees with the pooled-vector intervention to within `3e-8` on eight queries. [Dense channel ablation](e5-geometry.json).

On a separate fit/validation partition, attenuation of signed **opposing** or **supporting** directions did not beat the intact configuration on validation, so unchanged E5 was chosen. [Signed attenuation study](e5-signed-geometry.json). These directions are distributed retrieval features, not isolated semantic concepts.

With the document index intact, physical removal of **the query encoder’s final whole block** costs **12.58 Exact recall points** (−14.94 to −10.42); removing the middle block costs only 0.21 (−0.50 to +0.03). Removing only the final FFN gains **0.54 points** (+0.04 to +1.26), but Partial recall drops **0.28 points**. It's an exploratory contrast across several masks, not proof of a safe improvement. Misalignment to the frozen item index could explain some losses. [Physical query-layer replay](e5-query-layers.json). The paired-index replay explicitly separates this from the jointly ablated model.

```sh
python experiments/activation_ablation/subspace.py --cache cache --fit-queries 32 --queries 96 --offset 1050 --compact --out experiments/activation_ablation/subspace-fresh.json
python experiments/activation_ablation/head_mediation.py --cache cache
python experiments/activation_ablation/attention_edges.py --cache cache
python experiments/activation_ablation/dense_geometry.py --cache cache
python experiments/activation_ablation/signed_geometry.py --cache cache
python experiments/activation_ablation/encoder_layers.py --cache cache
```
