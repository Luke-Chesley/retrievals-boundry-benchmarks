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

### Natural edges and attribute-type transfer

Among 2,000 further ESCI queries, the exact single-item-token pairing and explicit query-number requirement produced only **one** Exact-vs-Irrelevant pair and **six** Exact-vs-Substitute pairs. Blocking the selected heads’ query-number edge cut the Exact-minus-Substitute margin by **0.61 logits** on those six (−0.90 to −0.37 nominal query bootstrap); matched control heads 6 and 3 changed it by just −0.009. The ordering did not flip on any of the six. The lone Exact-vs-Irrelevant pair moved in the same direction, but one observation is not inference. [Natural ESCI edge test](natural-edges.json).

Natural judged WANDS color queries had only **five** usable Exact-vs-Partial matches with conflicting metadata, **none** with both colors explicit in both titles. The edge effect in that set was essentially zero in the selected heads. For a separate controlled test, take authentic catalog titles identical after removing their differing stated colors (confirmed by structured Color), and generate both color-query orientations from their shared product class. There were only **five product pairs** in four classes, yielding **ten** generated queries. The intact model already orders all ten correctly. Blocking the same two heads’ query-color edges reduced the cluster-weighted margin by **1.35 logits**, versus −0.01 for norm-matched control heads; boosting by one attention-logit unit increased it by **0.65**, without changing accuracy. This supports color transfer on narrowly constructed inputs, not improved judged retrieval. [Natural WANDS matching](wands-color-edges.json), [catalog-derived controls](catalog-color.json).

### Dense width sweep

Using a predeclared channel count series 8/16/32/64, neutralizing contrast-selected E5 directions on the query only costs **1.61/2.96/3.74/6.97** judged Exact recall points. Using the same mask on the renormalized document vectors and query yields **+0.09/−0.02/−0.22/−1.12**, respectively. For 32 channels the fixed random query-only control change is only −0.57 points, but its removed query energy is smaller; the energy-band control loses 1.16 points. Larger drops are not solely determined by number of channels or energy. These runs reuse the same WANDS test cohort and are sensitivity analysis, not method selection. [8](e5-geometry-8.json), [16](e5-geometry-16.json), [32](e5-geometry.json), [64 channels](e5-geometry-64.json).

```sh
python experiments/activation_ablation/natural_edges.py --cache cache
python experiments/activation_ablation/wands_color_edges.py --cache cache
python experiments/activation_ablation/catalog_color.py --cache cache
python experiments/activation_ablation/dense_geometry.py --cache cache --channels 16 --out experiments/activation_ablation/e5-geometry-16.json
```

## Does strengthening a discovered pathway help?

The fixed edge-gain policies were tested on **91** natural single-number-query test lists. The selector kept **frozen** MiniLM. A +1 boost in the selected heads increased synthetic shopping margin by **0.47 logits**, but still admitted **100%** of judged complements on this natural slice, increased Irrelevant admission by 0.32 points, and did not fix below-floor Substitute retention. On **53 further numeric test queries**, the pairwise-trained two-head edge edit also selected **frozen**. Training could learn different gain signs (one low-regularization fit chose +1.43 and −0.57), but the held-out outcome did not justify enabling them. Whole-head scaling on 80 test queries selected attenuation in the matched control heads, not amplification in the localized heads; nDCG@10 changed only **+0.03 points**, complement admission was unchanged, and both positive retention rates fell slightly. The specific pathway is causally involved, but it is not an improvement knob by itself. [Fixed edges](edge-gain.json), [fit-only pairwise edges](fit-edge-gain.json), [whole-head gain](head-gain.json).

To distinguish number matching from negation, the authored polarity test counterbalances “with” and “without” for the same product and feature. In the harder paraphrased exclusion cases, the intact model got just **3/9** correct. Boosting the feature token in the two selected heads **reduced** the margin further by **0.26 logits**, even though boosting it helped affirmative queries. This cautions against a general attention boost without an intent check. [Negation controls](negation.json).

Separately zeroing selected heads’ last-block **query**, **key**, or **value** projection columns and bias entries reduces synthetic margins, and outputs are distinct from the norm-matched head controls. As expected, Q versus K removal gives nearly the same effect here because either makes the affected heads’ token similarities nearly uniform. [Physical Q/K/V masks](qkv-ablation.json), [single-head interaction and raw attention](head-interaction.json), [six-layer attention traces](head-trace.json).

## Can alignment or reindexing rescue a pruned dense encoder?

The apparent gain for dropping the final E5 FFN on the query path **reversed after a full catalog reindex**. Query-only gave **+0.54 Exact / −0.28 Partial recall points**, versus **−0.32 Exact / −1.30 Partial** when the same removal was applied to both query and item encoders. The full-index intervention changes the deployment recommendation: do not prune this FFN based on the query-only result. [Paired physical reindex](e5-reindex-ffn.json).

As an alternative with the item index frozen, fit a label-free mapping from last-block-bypassed E5 query vectors back to the intact geometry. A ridge map on 900 public ESCI fit queries plus 78 unlabeled WANDS fit queries recovered most of the Exact deficit: **−12.58 → −2.16 points** on the unchanged 352-query test; Partial remained **−4.72 points**. No shortened candidate met the validation Partial-loss guard of 1 point, so none was chosen as production-ready. These are relevance/candidate results, not latency measurements. [Fit and validation audit](e5-early-exit-alignment.json).

```sh
python experiments/activation_ablation/edge_gain.py --cache cache
python experiments/activation_ablation/fit_edge_gain.py --cache cache
python experiments/activation_ablation/head_gain.py --cache cache --compact
python experiments/activation_ablation/negation_probe.py --cache cache
python experiments/activation_ablation/qkv_ablation.py --cache cache
python experiments/activation_ablation/head_interaction.py --cache cache
python experiments/activation_ablation/head_trace.py --cache cache
python experiments/activation_ablation/encoder_reindex.py --cache cache
python experiments/activation_ablation/align_early_exit.py --cache cache
```

Dropping the **whole final E5 block** from both encoders after reindexing mitigated but did not remove the loss. The joint edit moves judged Exact recall by **−5.84 points**, compared with **−12.58** for query-only and **−16.65** for item-only. Partial recall drops **12.80 points**, and judgment coverage also falls. This separates genuine loss of ranking signal from query/index mismatch; it is not sufficient to edit both towers consistently. [Matched full reindex](e5-reindex-block.json), `python experiments/activation_ablation/encoder_reindex.py --cache cache --kind block --out experiments/activation_ablation/e5-reindex-block.json`.

### Fixed query-side ablations in three outside domains

With the original indexes intact, bypassing E5’s whole final block reduced first-stage nDCG@10 by **5.76 points** on NFCorpus, **15.42** on SciFact, and **22.66** on ArguAna. The corresponding Recall@500 drops were 2.49, 4.10, and 7.61 points. Removing just the final FFN was much less disruptive and inconsistent in direction: Recall@500 changed **+0.27 / −0.33 / +0.21** points, respectively. No edits were selected on these test labels. This replay does not indicate that removing the FFN is a portable retrieval improvement. [Transfer tables](e5-query-transfer.json), `python experiments/activation_ablation/encoder_domain_transfer.py --cache cache`.

## How the ablation targets were picked

These are **diagnostic masks**, not repairs of preselected ranking errors. The 24 classifier coordinates were ranked by absolute same-query acceptable-minus-Complement activation contrast **times the corresponding classifier weight** on fit queries. Large fit activations alone and large static weights alone were separate controls. The FFN masks ranked fit contrasts multiplied by outgoing weight norms; attention heads ranked the norm of the fit contrast after applying their output projection. Same-size, norm-matched alternatives were fixed controls, not weights discovered from the held-out test.

The dense E5 channel selection used the average signed per-query coordinate contribution `q[j] × (mean Exact document coordinate[j] − mean Irrelevant document coordinate[j])`, then ranked absolute values. Random, energy-band, high-energy and low-energy masks separate relevance contrast from raw embedding energy. Whole-block removals and query/item token interventions use fixed architectural positions or matched token changes; they are distinct from discovering a privileged model weight. [Code and results for diagnostic masks](subspace.py) · [dense channel method](dense_geometry.py) · [methods for choosing targeted repairs](../single_result_edit/SELECTION.md).

### Which part of a learned sparse edit caused the candidate changes?

For the 128-coordinate guarded MiniLM patch on the 47,084-title ESCI index, rebuild four physical checkpoints: original, full edit, only its **13 LayerNorm scale** updates, and only its **115 bias** updates. Rolling back a family restores the pretrained value; it does not zero the weight or fine-tune the other family. Membership events refer to known Exact products, and the item index stays frozen.

On the original 256 queries, the scale-only arm changed **2,343** candidate slots vs **12,711** for the full patch, giving **+0.165** Exact and **+0.309** Substitute recall points. The bias-only arm changed **12,076** slots and gained **+0.348** Exact and **+0.020** Substitute points. The full edit gave **+0.285** and **−0.103**. Bias alone reproduced eight of the full patch's 12 known Exact admissions that scale alone did not, and six of its seven Exact evictions. Three admissions appeared under either family alone, and one appeared only with both. The aggregate effects do not add: changing rank thresholds changes which items compete. The scale-only interval excludes zero on this exploratory replay, which is not an independent confirmation or a final-reranker improvement. [Physical rollback and paired intervals](minilm-sparse-protected-rollback.json) · [Original weight-selection and fit](../single_result_edit/SELECTION.md).

```sh
PYTHONPATH=. python experiments/activation_ablation/sparse_group_rollback.py --cache cache \
  --recipe experiments/quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected.json \
  --out experiments/activation_ablation/minilm-sparse-protected-rollback.json
```

### Can cached item directions be updated without running every title through the encoder?

The final LayerNorm gives a mean-pooled vector `x = gamma * z + beta`, where `sum(z) = 0` because centering happens before the same affine transform at each token. The cache keeps only the unit vector `u = x / R`. If the pretrained scale entries are nonzero and the affine bias identifies the lost norm, then

```text
R = sum_j(beta_j / gamma_j) / sum_j(u_j / gamma_j)
```

This recovers the edited direction from the original **unrounded** normalized document vector without accessing its token states. It does not apply as-is to already quantized vectors, zero scales, degenerate sums, other pooling/transform orders, or edits earlier in the network. The script uses float64 for the reconstruction, compares both unrounded embeddings and row-int8 bins against real edited ONNX title forwards in matched batches, and does not treat a sampled equivalence check as full physical re-encoding.

```sh
PYTHONPATH=. python experiments/activation_ablation/layernorm_reindex_from_vectors.py --cache cache \
  --recipe experiments/quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected.json \
  --out experiments/activation_ablation/minilm-sparse-reconstructed-reindex.json
```

On **768** fixed titles taken in 16 complete 48-item batches, the reconstructed vectors matched **every int8 bin** for both weight recipes; the largest unrounded error was **2.98 × 10⁻⁸**. On the reconstructed full 47,084-title index, applying the 13 scale updates to both encoders moved the same test queries' Exact recall by **−0.079 points** instead of **+0.165** for the query-only edit. The 128-weight patch's both-tower result was **+0.155** instead of **+0.285** points. These are small first-stage effects and the paired intervals for both-tower Exact recall include zero. Product-only and query-only are separately reported as controls. [Reconstruction, physical checks and all ranked metrics](minilm-sparse-reconstructed-reindex.json).

### Do the four selected scales work independently?

Starting from the locked float-trained four-coordinate recipe, enumerate all **16** subsets without refitting. Trace the centered, normalized LayerNorm input and predict the change for each stored scalar as `delta_gamma × normalized_input`. Validation alone selects among subsets that do not lose more than 0.25 points of Substitute recall or first-stage judged nDCG@10. It kept **267, 319, 364**: Exact recall tied the full four-coordinate edit on validation and the smaller edit won the tie. Physical checkpoints for both subsets reproduced their simulated top-500 memberships on **384/384** validation and original-test queries. In test replay the three weights gained **+0.244** Exact points, lost **0.138** Substitute points, and made **1,235** replacements versus **1,401** for the four. Both tested Exact intervals include zero or touch it.

Within this fixed set of four, coordinate **267** had the largest average positive marginal Exact-recall effect over all addition orders, while **99** and **319** had negative average effects in the same diagnostic. This partitions the measured effects of this fit; it does not establish a general relevance feature or select on test. [All subsets, exact weights, selection and physical replay](minilm-scale-four-coalition.json).

```sh
PYTHONPATH=. python experiments/activation_ablation/sparse_coalition.py --cache cache \
  --recipe experiments/quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected-scale.json \
  --out experiments/activation_ablation/minilm-scale-four-coalition.json
```

Then physically replay each single scalar in isolation without rebuilding the item index. **267** by itself (stored delta **−0.1493470371** in the final LayerNorm scale tensor) reproduced the three-coordinate patch's **+0.244** point Exact average on the original test queries, but lost **0.108** points of Substitute recall and changed **872** candidate slots. Its paired Exact interval was **[−0.033,+0.749]** points. The other physically tested singleton Exact changes were **−0.391**, **−0.391**, and **+0.081** points for **99**, **319**, and **364**. All singleton candidate sets agreed with the simulator on 384/384 queries. The 267 result is a diagnostic of the locked fit, **not** a validation-selected singleton or a claim of final-head improvement. [Physical singleton controls](minilm-scale-four-coalition-singletons.json), reproduced by adding `--physical-singletons` to the command above and using the singleton output filename.

**Rounding-aware selection found the same coordinate.** Repeat all 16 subsets using the separately fitted rounding-aware shortlist (**11, 99, 267, 364**), with the same original validation rule. It selects just **267**, with a stored delta of **−0.1512365341**. The float diagnostic and the rounding-aware selected singleton each admitted **three** known Exact items from original ranks **501–520** and evicted **one** in the original test cohort. The four-weight rounding-aware edit admitted **four** from the same band and evicted **zero**. No physically replayed subset admits a known Exact from below rank 520 in this test; the small gains come from a few near-boundary events, not recovery from deep in the original retrieval. These are the same test queries, not independent confirmations. [Float rank-band events](minilm-scale-four-coalition-events-float_query_training.json) · [Rounding-aware selection and events](minilm-scale-four-coalition-events-quantized_query_training.json).

```bash
A=experiments/activation_ablation
P=experiments/quantized_weight_edit
for mode in float_query_training quantized_query_training; do
  PYTHONPATH=. python "$A/sparse_coalition.py" --cache cache \
    --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
    --mode "$mode" --physical-singletons --event-census --out "$A/minilm-scale-four-coalition-events-$mode.json"
done
```

**A fixed catalog alone was not a fair transfer check.** On 96 disjoint fresh queries, the original 47,084-title index contained only **26 of 823** known Exact items and any known Exact item for only **11** queries. Neither the one-, three-, nor four-coordinate float recipe changed known Exact recall on these reachable judgments, even though the singleton replaced **342** candidate slots across **85** queries. Low judgment coverage prevents taking that as evidence of no transfer. [Fresh-query fixed-index control](minilm-scale-small-coalitions-fresh-fixed-candidates.json).

```bash
A=experiments/activation_ablation
X=experiments/single_result_edit
p=experiments/quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected-scale.json
PYTHONPATH=. python "$X/esci_layernorm_select_served.py" --cache cache \
  --heldout-offset 5500 --freeze-catalog --candidates-only \
  --recipe "$p" "$p" "$p" --mode float_query_training float_query_training float_query_training \
  --masks -1 2 14 --out "$A/minilm-scale-small-coalitions-fresh-fixed-candidates.json"
```

For a coverage-matched comparison, `esci_matched_catalog.py` builds one index for both cohorts, reusing all original item vectors and encoding only missing product IDs from the second sample. The joined title index is an offline diagnostic: each arm sees the same products, including the products with labels in both cohorts, and the trained weights stay untouched.

The resulting shared index has **52,056** titles (4,972 new to the original index) and all **823** known Exact products across all **96** fresh queries. On this common index, the float singleton gained **0.056** Exact-recall points on the original 256 queries and **0.000** on fresh queries. The three and four coordinate arms also gained **0.000** Exact on fresh queries. All three added **0.039** Substitute points there. This puts the original singleton's **+0.244** Exact points in context: most of the gain did not survive even for the same queries after index growth, and no Exact gain appeared on the new query cohort once its positive judgments were reachable. [Same-catalog candidate transfer](minilm-scale-small-coalitions-coverage-union-candidates.json).

On the original catalog the three float arms changed known Exact candidate membership on a combined **four of 256** queries. In a conditional reranker replay of those four queries, each arm moved **one newly retrieved** known Exact product into the top ten, versus identity, with no extra known Irrelevant in those heads. This verifies a particular handoff success, not a population-wide reranker lift: changes among unjudged items can also move the final head on the other 252 queries. [Conditional final-head replay](minilm-scale-small-coalitions-original-conditional-head.json).

```bash
A=experiments/activation_ablation
X=experiments/single_result_edit
p=experiments/quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected-scale.json
PYTHONPATH=. python "$A/esci_matched_catalog.py" --cache cache \
  --recipe "$p" --masks 2 14 15 --out "$A/minilm-scale-small-coalitions-coverage-union-candidates.json"
PYTHONPATH=. python "$X/esci_layernorm_select_served.py" --cache cache \
  --test-original --changed-exact-only --with-candidate-metrics \
  --recipe "$p" "$p" "$p" --mode float_query_training float_query_training float_query_training \
  --masks -1 2 14 --out "$A/minilm-scale-small-coalitions-original-conditional-head.json"
```

The rounding-aware scalar gave effectively the same coverage-union result: **+0.056** Exact recall points on the original cohort and **0.000** on the fresh cohort. In a separate fresh final-head replay on the original, low-coverage index, every tested scale/bias arm tied identity at **10 known Exact / 4 known Irrelevant**, even though some top-ten memberships moved. This is consistent with the coverage limitation, not a stronger transfer test. [Rounding-aware union replay](minilm-scale-small-coalitions-coverage-union-qat-candidates.json) · [Fixed-index fresh top ten replay](minilm-sparse-protected-rollback-fresh-head.json).

### Can the single weight help without churning the full candidate list?

Keep baseline ranks **1–499** unchanged. Use the one rounding-aware scalar selected on validation to compare the baseline rank-500 item with items originally at **501–520**. Admit at most one item, and only when its edited similarity beats rank 500 by the selected margin. Choose the margin on validation, with identity as an option. All settings tied identity on the judged validation metrics even though the least restrictive setting made **91** swaps. Identity won the fewest-swaps tie-break. On the shared 52,056-title index, the zero-margin diagnostic reduced **891 → 182** original and **344 → 69** fresh replacements, but increased Exact recall by **0.000** points on either cohort. The unrestricted edit's original gain was **+0.056** points. This does not justify enabling the policy. [Validation sweep and both cohorts](minilm-scale-singleton-one-slot-union.json).

```sh
A=experiments/activation_ablation
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$A/esci_single_scalar_tail_gate.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --coalition "$A/minilm-scale-four-coalition-events-quantized_query_training.json" \
  --out "$A/minilm-scale-singleton-one-slot-union.json"
```

### Resumable final replay and full physical reindex

The full reranker checks have no relevance-conditioned query filtering. The original-index replay compares both scalar and four-weight variants; the fresh replay scores the common candidate union per query for the rounding-aware variants on the coverage-matched 52,056-title index. The physical reindex check runs the actual patched encoder over each title, in the same length-sorted 48-title batches used by the original catalog, then compares every candidate-list rank to the reconstruction. Optional local progress paths let these procedures resume with the same inputs without checking checkpoints into Git.

```bash
A=experiments/activation_ablation
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
r="$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json"
PYTHONPATH=. python "$X/esci_layernorm_select_served.py" --cache cache --test-original \
  --with-candidate-metrics --with-intervals --recipe "$r" "$r" "$r" "$r" \
  --mode float_query_training float_query_training quantized_query_training quantized_query_training \
  --masks 2 -1 4 -1 --progress cache/original-small-scalars-head-progress.json \
  --out "$A/minilm-scale-small-coalitions-original-all-head.json"
PYTHONPATH=. python "$A/esci_matched_catalog.py" --cache cache \
  --mode quantized_query_training --recipe "$r" --masks 4 15 --replay-fresh-heads \
  --progress cache/fresh-union-qat-head-progress.json \
  --out "$A/minilm-scale-small-coalitions-coverage-union-qat-head.json"
PYTHONPATH=. python "$A/layernorm_reindex_from_vectors.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected.json" --families scale_only \
  --full-physical --progress-dir cache/physical-scale-title-blocks \
  --out "$A/minilm-sparse-physical-reindex-confirmation.json"
```

**All-query check.** In the entire original 256-query test, identity returned **899 known Exact / 196 known Irrelevant** top-ten slots. All four physical edited arms returned **900 / 196**. The single-coordinate variants changed four top-ten sets; the four-coordinate arms changed five or six. The paired Exact interval per query was **[0, 0.01172]**, which includes no gain. On the fresh 96-query cohort with full judgment coverage in the shared index, the rounding-aware single- and four-weight variants and identity all returned **369 / 59**; one top-ten set changed under each edit. These results validate a targeted repair, not a reliable average gain. [All original heads](minilm-scale-small-coalitions-original-all-head.json) · [All fresh heads](minilm-scale-small-coalitions-coverage-union-qat-head.json).

**Full physical catalog check.** The actual edited MiniLM checkpoint re-encoded all **47,084** titles. The reconstruction and physical index had identical top-500 sets on **256/256** original test queries. Their ordered top 500 agreed on **245/256**; 23 title rows differed in at least one rounded int8 bin despite a maximum unrounded coordinate error of **2.98e−8**. The query-only edit gained **0.165 pp Exact recall**; the physical two-tower edit lost **0.079 pp** relative to identity. The reconstruction reproduced this sign and the same recorded metric deltas for this patch. The resumable final invocation reused all 25 encoded blocks; that invocation's elapsed time is **not** the cost of encoding the full catalog. [Physical comparison and quantized differences](minilm-sparse-physical-reindex-confirmation.json).
