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

## Pairwise loss on missed positives

I replaced the judged-list training term with weighted logistic comparisons: each judged missed Exact from 501–2,000 outranks a lower-grade judged result already inside 500. Irrelevant negatives get full weight; lower-grade non-Irrelevant items receive 0.3 weight. The frozen score anchor, Partial margin control, and validation decision stay the same.

| Quantized training | Exact@500 Δ | Partial@500 Δ | nDCG@10 Δ | Irrelevant Δ |
|---|---:|---:|---:|---:|
| [BGE / 6 bits](wands-bge-6-pairwise.json) | +0.17 pp | −0.26 pp | −0.01 pp | −0.53 per list |
| [E5 / 8 bits](wands-e5-8-pairwise.json) | +0.05 pp | +0.09 pp | +0.04 pp | −0.13 per list |

The pairwise objective had a better tradeoff than the guarded listwise recipe here, especially for BGE, but comparison with its float-training control does not show that learning through the quantizer helped. Both Exact-recall intervals cross zero, and both selected pairwise patches changed all 352 test candidate sets.

```sh
PYTHONPATH=. python experiments/quantized_weight_edit/run.py --cache cache --model bge --bits 6 --partial-guard .5 --objective pairwise --out experiments/quantized_weight_edit/wands-bge-6-pairwise.json
```

### How the sparse support was selected

Start with the full fit-only LayerNorm update, then rank candidate coordinates by their expected typical change to a query embedding channel: `abs(delta_bias)` for bias and `abs(delta_scale) × RMS(fit activation)` for scale. Fix the top **16** or **64** coordinates before retraining and force every other optimizer update to zero. Validation can pick either support, and unchanged baseline is still eligible. This searches only supports proposed by the full fit, not every 16- or 64-weight combination.

For [BGE / six bits with the pairwise target](wands-bge-6-sparse.json), validation picked 64 weights. The quantization-aware version delivered **+0.36 points Exact recall@500** (paired interval **−0.24 to +1.14**), **−0.40 Partial recall** and **−0.14 nDCG@10**, with a mean decrease of **0.38** judged Irrelevant candidates. It changed every test candidate list and did not meet the held-out Partial guard. Sparsity limits how many weights change, not how many queries change.

## ESCI check

The [listwise](esci-e5-8-protected.json) and [pairwise](esci-e5-8-pairwise.json) E5/8-bit runs both used an independent sampled **9,054-product** catalog. Only **13 of 192** fit queries supplied a judged Exact miss in ranks 501–2,000 plus a valid weaker comparator. Neither training mode under either objective made it past validation with a useful edit, so all four selection policies returned the unchanged checkpoint. That is a no-promotion result for this sample and mining rule, not evidence that ESCI retrieval cannot be improved.

```sh
PYTHONPATH=. python experiments/quantized_weight_edit/run.py --cache cache --model bge --bits 6 --partial-guard .5 --objective pairwise --sparse-support 16 64 --out experiments/quantized_weight_edit/wands-bge-6-sparse.json
PYTHONPATH=. python experiments/quantized_weight_edit/run.py --cache cache --dataset esci --model e5 --bits 8 --partial-guard .5 --objective pairwise --out experiments/quantized_weight_edit/esci-e5-8-pairwise.json
```

**Larger ESCI follow-up.** Expanding the catalog to **17,324 products** and using a new 256-query test slice gave 54 useful training shortlists from 512 fit queries, with valid cross-boundary pairs on 50 (versus 13 useful fit lists in the smaller run). I fit the guarded pairwise objective with 16- and 64-coordinate supports and selected from 96 validation queries. Neither the float-training nor the rounding-aware arm beat the unedited model under the validation rule. The larger sample reduces the specific “too few fit pairs” concern but does not support a shared sparse patch under these settings. [Expanded ESCI results](esci-e5-8-sparse-expanded.json).

```sh
PYTHONPATH=. python experiments/quantized_weight_edit/run.py --cache cache --dataset esci --esci-fit 512 --esci-val 96 --esci-test 256 --esci-offset 6750 --model e5 --bits 8 --partial-guard .5 --objective pairwise --sparse-support 16 64 --out experiments/quantized_weight_edit/esci-e5-8-sparse-expanded.json
```

### Protected boundary margins with a sparse linear program

Fit a local linear approximation to rounded-query cosine margins on the shared 52,056-title ESCI catalog. Rank scale coordinates by absolute mean repair gradient on the **fit set**. Search 4, 16, and 32 proposed coordinates at three L1 budgets. The repair terms put each judged Exact item from baseline ranks 501–650 against a judged weaker item from ranks 450–500. The protected arm must preserve at least 75% of the initial *linearized* margin for judged Exact/Substitute incumbents against the original rank-501 product; the unguarded arm uses the same repair loss and budgets without those constraints. Validation selects against identity under Substitute, nDCG and Irrelevant guards. Replay materialized weights with the original, uninstrumented ONNX model. The trace is used only for the pre-scale features: requesting its extra output produced up to 7.2e−7 output drift, large enough to matter for ties, so it is not the retrieval baseline.

There were **10** eligible repair pairs and **221** protected margins. The unguarded arm selected identity. The protected arm had a small validation gain and selected a 32-coordinate proposal with **16 actual stored changes** and no predicted violations of its fit-only floors. On the original **256** and fresh **96** held-out queries, it improved neither Exact nor Substitute recall and replaced **274** and **94** candidate slots, respectively. Judged nDCG@10 fell slightly on each cohort, and the original cohort admitted one additional known Irrelevant. This is a failed transfer test, not evidence that predicted local margin protection guarantees deployed rank protection. [Exact weights, validation trials, held-out metrics and bootstrap intervals](minilm-protected-boundary-lp-v2.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_boundary_margin_lp.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --out "$P/minilm-protected-boundary-lp-v2.json"
```

### Matched static versus refreshed fit negatives

[STAR/ADORE](https://arxiv.org/abs/2104.08051) motivates reranking fit negatives as a retriever changes. This pilot is **not ADORE**: it edits the query model's final LayerNorm scales while keeping the shared 52,056-title index fixed. It separates negative refresh from additional optimizer steps. Choose at most three judged Exact misses per fit query from original ranks 501–1000. Require a judged Irrelevant or Complement in ranks 250–500 and use the judged weaker item closest to the cutoff, never a product with unknown relevance. Both arms keep those Exact products, query set, and number of pairs fixed. The static arm keeps the original negative; the refreshed arm picks the closest judged weak incumbent at the next iteration, falling back to the original if none is present.

Both arms relinearize the query cosine margin at each of three successive proposals. Order parameter support by absolute mean initial fit gradient, and try 16, 32, or 64 scale coordinates with total L1 edit budgets of 0.08, 0.24, or 0.48 from the original weights, not per step. Both arms preserve the same 75% baseline-linearized margin floors. The validation selector compares against identity, permits at most 0.25 percentage points of loss in Substitute recall and judged first-stage nDCG@10, and permits no increase in mean known Irrelevant. Up to three distinct simulated validation winners per arm are physically written and checked again; selection requires positive physical validation Exact gain and uses churn to break ties. The original and fresh queries are held out from both selection and mining.

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_refreshed_margin_lp.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --out "$P/minilm-static-vs-refreshed-margin-lp.json"
```

**Result.** Broader windows increased the observed repair supply from 10 to **134 fit pairs on 86 queries**. The refreshed winner changed one negative, and no trial changed more than three at any single step. Static chose nine stored scales at iteration one; refreshed chose eight at iteration two. Both picked 32 proposed coordinates / 0.08 L1, preserved all 221 predicted fit floors, and physically reproduced the **+0.087 percentage point** Exact gain on 128 validation queries. Held out, neither gained Exact recall on the original 256 or fresh 96 queries. Both added one known Irrelevant to each cohort's top-500 totals. Static replaced 182 original / 73 fresh slots; refreshed replaced 185 / 72. Fresh Substitute recall moved +0.037 points for both (paired interval touches zero). In this small-edit, sparsely judged regime, refreshing did not help. That does not rule out larger changes or richer annotations. [Trials, exact weights, physical results, and paired intervals](minilm-static-vs-refreshed-margin-lp.json). 
**Final reranker check.** The two locked physical edits and identity had identical top-ten memberships on every one of the 352 held-out queries. On the shared 52,056-title catalog, each arm had **887 known Exact / 196 known Irrelevant** on the original 256 queries and **368 / 57** on the fresh 96. Each query uses a single common cross-encoder score pass over the candidate union of these three arms; absolute counts from a different arm union are not a matched comparison. All first-stage metrics reproduced exactly before reranking. [Final-head replay and paired intervals](minilm-static-vs-refreshed-margin-lp-heads.json).

```sh
P=experiments/quantized_weight_edit
A=experiments/activation_ablation
PYTHONPATH=. python "$A/esci_matched_catalog.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --fit-report "$P/minilm-static-vs-refreshed-margin-lp.json" \
  --replay-original-heads --replay-fresh-heads --progress cache/refreshed-heads-progress.json \
  --out "$P/minilm-static-vs-refreshed-margin-lp-heads.json"
```


### Actual cutoff versus a judged proxy

The same experiment adds two controls that compare the same judged misses to the actual rank-500 score, regardless of the occupant's grade. Use rank 501 only when the positive itself occupies rank 500. Keep the original judged-gradient support ordering, fit target set, 221 incumbent floors, iteration schedule and validation rule identical across all four arms. A rank-500 competitor acts as a threshold and is not a relevance label. The two earlier judged controls reproduced identically.

Both cutoff arms chose the **same eight stored scales** (16 proposed coordinates and L1 0.08) in round one, before refresh. The refreshed path did explore proposals with up to 82 of 86 fit queries changing cutoff competitor, so unlike refreshed judged mining, the intervention could substantially change pair identities. Yet no such later proposal won validation. The selected cutoff edit had the same **+0.087-point** physical validation Exact gain as the judged arms with **89**, not **107–110**, validation replacements. On the original 256 and fresh 96 held-out queries it added **zero Exact and zero Substitute recall** and **no known Irrelevant**, with 173 / 73 replacements. This was less disruptive than the judged edit on the original cohort, not a relevance improvement. [Four-arm results, exact weights, and paired intervals](minilm-actual-vs-judged-cutoff-lp.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_refreshed_margin_lp.py" --cache cache --compare-cutoff \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --out "$P/minilm-actual-vs-judged-cutoff-lp.json"
```

### Soft rank over a fixed cutoff shoulder

[Recall@k Surrogate Loss](https://openaccess.thecvf.com/content/CVPR2022/papers/Patel_Recallk_Surrogate_Loss_With_Large_Batches_and_Similarity_Mixup_CVPR_2022_paper.pdf) motivates replacing the discrete count of items scoring higher than a target with smooth comparisons. This pilot is not a reproduction of that image-retrieval method: it keeps the same sparse query-side edit protocol and adds one fixed-shoulder comparator arm to the four controls above. Each fit Exact target competes against baseline ranks 400–1,000, excluding itself. Count the top 399 as above it and items beyond the shoulder as below it. The per-query temperature is the baseline score gap between ranks 450 and 550 divided by eight, with a 0.0001 floor. The local optimizer pushes the resulting soft rank below 500 without using the competitors' labels. The true held-out rank is still measured against the whole catalog, not the approximated shoulder. The support, budget, floors and physical validation remain matched to the pair-based controls.

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_refreshed_margin_lp.py" --cache cache --compare-cutoff --soft-rank \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --out "$P/minilm-soft-rank-crossing-lp.json"
```

**Result.** The four prior controls reproduced exactly. The soft-rank arm selected 16 stored LayerNorm scales, on the 16-coordinate / L1 0.24 first-round proposal; all predicted fit guard floors held. Its physical +0.087-point validation Exact gain tied the four controls and needed 172 validation replacements, compared with 89 for the actual-cutoff patch. Exact and Substitute recall were unchanged on both held-out cohorts, but the edit replaced 326 original and 124 fresh slots, more than each matched control. It added one known Irrelevant on the original and none on the fresh set. Original judged nDCG@500 was down 0.028 points (paired 95% interval −0.058 to −0.004 points). [Five-arm report, exact stored edits and intervals](minilm-soft-rank-crossing-lp.json).

### Expanded fit bank on the same catalog

The earlier cutoff arms could only learn from a judged Exact miss if the fit query also had a judged weak incumbent. The actual-cutoff method doesn't need that weak label. This ablation fits four nested Exact target banks: the original judged-eligibility policy; all eligible misses on the original 2,048 fit queries; then up to 2,048 or 4,096 more official training queries from after the original fit and validation samples. Exclude every normalized query already in the original fit, validation, or test cohorts. Project judgments onto the unchanged shared 52,056-title index and accept at most three known Exact products per query from baseline ranks 501–1,000. Additional products are never indexed, and unjudged candidates receive no target grades. Each target competes against the original rank-500 score.

Only the fit target bank changes. The L1 grid, baseline-gradient support order, protected fit margins from the original 2,048 queries, physical validation and holdout queries stay fixed. Fit one LP per support/budget combination and select by validation Exact recall, using the same Substitute, nDCG and Irrelevant guardrails as the matched cutoff study. Compare to identity and replay up to three distinct simulated finalists per bank physically. Additional query ranks are computed in 256-row chunks to bound score-matrix memory.

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_expanded_cutoff_lp.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --extra-fit 4096 --out "$P/minilm-expanded-fit-bank-lp.json"
```

**Result.** The judged-eligible control reproduced the prior actual-cutoff weights and held-out metrics exactly. Banks yielded **134, 504, 538, and 575** pairs across **86, 352, 381, and 413** fit queries, respectively. Of the 4,096 new queries, 61 provided a qualifying Exact miss after fixed-index projection and ranking. The original-only broader bank chose identity. The half and full expansions chose 35 and 34 stored scales under L1 0.48, versus eight at L1 0.08 for the control. All nonidentity winners gained the same **+0.087 Exact recall points** in physical validation. The full expansion moved 525 original / 196 fresh slots, admitted two more known Irrelevant on original and one on fresh, gained **+0.056 original Exact points** (paired 95% interval **[0.000,+0.167]**), and gained neither Exact on fresh nor Substitute on either. The half expansion gained no Exact on either cohort. This is not a robust improvement. [First-stage results and all stored weights](minilm-expanded-fit-bank-lp.json).

**Original and fresh final reranker.** On the original 256 queries, identity and the full expansion both finished at **890 known Exact / 199 known Irrelevant**. The half expansion changed one top-ten set and finished **891 / 198**; the paired Exact delta per query was +0.00391 with a 95% interval **[0,+0.01172]**. On all 96 fresh queries, every arm finished **369 / 57**, with one top-ten set changed by each expansion. Both cohorts use a separate, matched common score pass per query for all four arms and identity. [Original and fresh final reranker results](minilm-expanded-fit-bank-lp-heads.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python experiments/activation_ablation/esci_matched_catalog.py --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --fit-report "$P/minilm-expanded-fit-bank-lp.json" --replay-original-heads --replay-fresh-heads \
  --progress cache/expanded-head-progress.json --out "$P/minilm-expanded-fit-bank-lp-heads.json"
```

**What was causal in the paired head change?** Re-score only cases flagged by the validated full replay, rebuilding precisely the same common candidate lists. The half bank evicted a known Irrelevant item from retrieval rank 499. The known Exact that moved into the head stayed at retrieval rank 109 in both arms, and there were no judged Exact candidate admissions or exits in that query. With common reranker scores, the gain came from removing a harmful candidate, not from retrieving a new positive. The full bank did admit an Exact at retrieval rank 487 on another query, but the head trade was Exact-for-Exact. Both fresh head changes swapped unjudged items. This is descriptive and was not used to choose any weights. [Grade, ranks and score thresholds for every changed head](minilm-expanded-fit-bank-head-attribution.json). To reproduce, run the original/fresh final-reranker command above with `--explain-changed-heads` and a separate output filename.

**Third-window audit, with fits locked.** Use a disjoint official test window at sorted offset 2,750 and width 1,024. Keep the original physical catalog and filter the cohort by coverage alone: at least three projected judgments including one Exact. All **115** qualifying queries were evaluated. They had **315 in-index Exact judgments out of 1,418** across their full labels, so the recall result is conditional on matching products present in the index. All arms tied baseline at candidate Exact and Substitute recall, and at **105 known Exact / 16 known Irrelevant** final slots after the full cross-encoder pass. Both expansion arms changed two top-ten memberships each; the full expansion changed 230 candidate slots. This confirms no observed transfer in this frozen-index audit, not an upper bound for a fully covered fresh catalog. [Third-window replay and paired intervals](minilm-expanded-fit-bank-lp-audit.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python experiments/activation_ablation/esci_matched_catalog.py --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --fit-report "$P/minilm-expanded-fit-bank-lp.json" --audit-offset 2750 --audit-window 1024 \
  --audit-queries 192 --replay-audit-heads --progress cache/expanded-audit-progress.json \
  --out "$P/minilm-expanded-fit-bank-lp-audit.json"
```

### Count predicted rank crossings instead of reducing mean slack

The paired control above minimizes average hinge deficit. The additional mixed-integer arm gives each of the same 575 Exact fit targets a binary reward for clearing its requested linearized cutoff margin. It uses the same target margin of 0.001, support order, coordinate cap, total L1 caps, incumbent floors and physical validation. An optimistic bound from the coordinate and L1 limits screens out a target only when it cannot clear the predicted margin even without incumbent constraints. The solver reports the measured predicted crossing count, screening bound, termination status and available relative optimality gap; each trial has a four-second limit, so a feasible incumbent need not be optimal. This optimizes the local approximation, never the measured test rank directly. [SciPy solver and status definitions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_expanded_cutoff_lp.py" --cache cache --count-crossings \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --out "$P/minilm-count-crossings-lp.json"
```

**Result.** The full-bank hinge controls reproduced their selected stored weights and candidate metrics. The mixed-integer arm found up to **six** protected predicted fit crossings, versus zero at the same 64-coordinate and L1 0.48 hinge setting. Its optimistic screening bound at that setting was 210 before incumbent guard constraints, not an estimate of how many can jointly cross. The largest proposals ran out of time with large reported gaps. Every simulated validation Exact gain was +0.087 points but admitted one additional known Irrelevant, and the one crossing achieved at the smaller 64-coordinate/L1 0.08 menu point did not improve validation Exact. The unchanged guardrails selected identity, so there was no alternative checkpoint to promote or test on held-out queries. [Full solver diagnostics and matched controls](minilm-count-crossings-lp.json).

**Margin sensitivity.** Repeat paired hinge and crossing-count arms on the same full bank at 0.000001 rather than 0.001. The relaxed hinge chose 33 weights under L1 0.48; it gained no held-out Exact and added two original / one fresh known Irrelevant. The relaxed count arm chose **13 stored scales** under L1 0.08 and a 16-coordinate proposal. Its local fit solution predicted eight crossings (solver reported 2.2% relative gap), and it physically gained the same +0.087 validation Exact points with 92 replacements instead of 280 for the original full-bank hinge. On the original held-out cohort, count yielded **+0.056 Exact points** (95% paired interval **[0.000,+0.167]**), the same aggregate gain as the original full-bank hinge, with **214** instead of 525 replacements. Fresh Exact and both Substitute recalls stayed flat; no additional known Irrelevant appeared on either cohort. This is lower collateral at a small, uncertain candidate gain, not a proven final-head lift. [All exact weights, controls, solver gaps and replay metrics](minilm-cutoff-reserve-sensitivity.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_expanded_cutoff_lp.py" --cache cache --count-crossings --near-zero-crossing \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --out "$P/minilm-cutoff-reserve-sensitivity.json"
```

**Full reserve reranker.** The selected 13-weight count edit tied identity on every cohort: **887/198** known Exact/Irrelevant on original 256, **368/57** on fresh 96, and **104/16** on the fixed-index audit 115. One original head changed: the 13-weight arm admitted the same judged Exact as the 34-weight full-bank edit (at retrieval rank 496 instead of 487), but that Exact displaced another Exact in the final top ten. No fresh or audit head changed. [Attribution](minilm-cutoff-reserve-sensitivity-attribution.json). Each baseline belongs to its own common candidate union, so compare only within this replay. [Paired full reranker results](minilm-cutoff-reserve-sensitivity-heads.json).

### Downstream-aware fit weights: admitting positives and evicting negatives

[Cascade ranking](https://doi.org/10.1145/2009916.2009934) motivates asking whether a first-stage change matters to the final head. These pilots are not a reproduction of that method. We hold the index, support order, incumbent floors, budgets and selection rule fixed. Both audits use only original and additional official **fit** queries. They score one pair at a time for a batching-independent fit teacher. If ten unaffected candidates strictly outrank every candidate under test, the exact no-gain decision permits an early exit. Validation and test keep the existing physical metrics and matched common-union reranker protocol.

- **Admissions.** Audit judged Exact targets from original ranks 501–560 in the 575-miss fit bank. Replace the grade-free rank-500 incumbent with each target. A target is useful only if that replacement increases the known final-head Exact count. Give useful targets five times the pair weight; the matched control gives the same weight to an equal count of tested, zero-gain Exact candidates within each 20-rank stratum.
- **Evictions.** Audit judged Irrelevant incumbents from original ranks 450–500. A removal is useful only if it lowers known final-head Irrelevant without losing known Exact, both when simply removing the item and when filling its slot with the original rank-501 product. This ensures the credit cannot come from the filler alone. Add all tested eviction margins to the same 575-miss objective. Then contrast uniform weights with fivefold weighting of useful removals or the same number of grade- and rank-stratum-matched zero-gain removals. The added margins only require an Irrelevant incumbent to score below the grade-free candidate at rank 501.

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/fit_expanded_cutoff_lp.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json" \
  --teacher-progress cache/cutoff-utility-fit-progress.json \
  --eviction-progress cache/cutoff-eviction-fit-progress.json \
  --out "$P/minilm-cutoff-downstream-weighted-lp.json"
```

**Result.** The admission audit covered 119 Exact targets on 105 fit queries and found four beneficial insertions; the eviction audit covered 84 known Irrelevant incumbents on 80 fit queries and found three beneficial removals. The singleton early exits saved scoring the full list for 100 and 76 queries respectively. Weighting useful admissions chose 32 weights, versus 19 for the ranked zero-gain control. Both gained zero held-out Exact; the useful arm moved 511 original / 188 fresh slots and added 2 / 1 known Irrelevant. The useful-eviction arm chose nine weights and the zero-gain control chose ten; uniform eviction training chose identity. Useful and zero-gain eviction policies tied at zero held-out Exact and lost 0.078 original Substitute recall points. Useful eviction moved 218 original / 74 fresh slots and added one fresh known Irrelevant; the zero-gain control moved 230 / 87 without more known Irrelevant. These are sparse fit signals, not a general rejection of downstream utility. [Fit counts, all physical validation and candidate results, and exact stored weights](minilm-cutoff-downstream-weighted-lp.json). 

**Final-head replay.** On the shared candidate unions, both weighted treatments and both rank-matched controls tied identity at **888 known Exact / 199 known Irrelevant** on the original 256 queries and **370 / 57** on fresh 96. The zero-gain eviction control changed one original head and the utility-weighted admission changed one fresh head; neither changed observed grade totals. The older half-bank control reproduced its one original Exact-for-Irrelevant improvement (889 / 198), not a new weighted win. [Reranker metrics and attribution](minilm-cutoff-downstream-weighted-heads.json).

### WANDS actual cutoff and two-swap cap

Move the hypothesis to [public WANDS](https://github.com/wayfair/WANDS), with the same 42,994-title catalog for both arms of each BGE and E5 retrieval model. Use the existing deterministic 96 fit / 32 validation / 352 test split. WANDS is independent of ESCI; its standard test split has been used in other project rounds. Only fit questions determine gradients and guards. In the admission arm, pair each known Exact at ranks 501–1000 with the actual rank-500 score, not a presumed weak label. In the joint arm, split objective mass equally between these admissions and known Irrelevant incumbents at ranks 450–500 competing with the grade-free rank-501 score. Keep the same mean initial admission-gradient support ordering, near-zero score margin, L1 grid, and the same fit incumbent margin floors for Exact and Partial products. Use identity as a real option and physically validate the shortlisted scale edits.

BGE had 72 admission targets, 339 weak incumbents and 958 positive protected margins; E5 had 69, 366 and 965, respectively. Both joint arms and the E5 admission arm selected identity. BGE admission selected 54 actual stored scales (64 proposed, L1 0.48), improved validation Exact by +0.043 points, and predicted no fit guard-floor violations. Its physical test gained **+0.041 Exact points** (paired 95% interval **−0.022 to +0.145**), lost **0.011 Partial points**, and removed a net eight known Irrelevant slots across 352 queries. It replaced **904** slots across **331** queries. This does not establish an improved retrieval policy. [BGE trial](wands-bge-cutoff-lp.json) · [E5 trial](wands-e5-cutoff-lp.json).

The cap reuses those locked 54 physical weights. Preserve the original ordered top 450; only accept actual promotions in the original ranks 501–2000, and only evict old tail slots that the physical edit would remove. Validation chose two swaps per query, tying unbounded validation Exact with 54 rather than 94 replacements. On the held-out split, the cap cut replacements **904 → 590** while keeping the Exact estimate at **+0.041 points** (paired interval **−0.022 to +0.144**), gained **+0.006 Partial points**, and removed seven known Irrelevant slots net. First-stage top-ten nDCG was identical by construction. This is a measured churn reduction, not proof of a relevance improvement. [All caps, fixed evaluation and paired intervals](wands-bge-cutoff-tail-policy.json).

```sh
P=experiments/quantized_weight_edit
for model in bge e5; do
  PYTHONPATH=. python "$P/fit_wands_cutoff_lp.py" --cache cache --model "$model"     --out "$P/wands-$model-cutoff-lp.json"
done
PYTHONPATH=. python "$P/wands_cutoff_tail_policy.py" --cache cache --model bge   --fit-report "$P/wands-bge-cutoff-lp.json" --out "$P/wands-bge-cutoff-tail-policy.json"
```

Full BGE head replay uses one common cross-encoder score map for identity, unbounded and capped lists. Add `--head-progress cache/wands-bge-tail-shared-head-progress.json` to the same tail-policy command with a distinct output path to reproduce or resume.

**Head-based validation and rounding sensitivity.** On the same 32 validation queries, comparing every cap with a single common score map gave **125 known Exact / 12 known Irrelevant** under every arm and no top-ten membership changes. A head-based selector therefore abstained rather than spend swaps; it did not use the 352 test outcomes. [Validation heads and selection](wands-bge-head-validation-cap.json).

Keeping the same 54 weights and two-swap cap without retuning at **6 / 8 / 10 bits / float** produced unbounded Exact point estimates of **−0.013 / +0.041 / +0.015 / +0.009 points**, and capped estimates of **−0.002 / +0.041 / +0.018 / +0.008**. The paired intervals all crossed zero. The cap reduced churn in each representation, largest at 6 bits (**1,571 → 650** swaps). Each precision uses its own identity and applies the same rounding precision to query and title rows. [Locked precision audit](wands-bge-cutoff-precision-audit.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_head_select_tail.py" --cache cache --model bge   --fit-report "$P/wands-bge-cutoff-lp.json" --out "$P/wands-bge-head-validation-cap.json"
PYTHONPATH=. python "$P/wands_cutoff_precision_audit.py" --cache cache --model bge   --fit-report "$P/wands-bge-cutoff-lp.json" --cap-report "$P/wands-bge-cutoff-tail-policy.json"   --out "$P/wands-bge-cutoff-precision-audit.json"
```

**Can training across precisions remove that sensitivity?** Compare 8-bit-only vs joint 6/8/10-bit fit over the same 72 Exact targets and 8-bit support ordering. Each precision compares against its own score cutoff and has its own known incumbent margins. Use the same support/L1 grid and select both arms on worst-precision validation Exact, then the sum of Exact deltas, then fewer swaps, accepting no net extra known Irrelevant at any precision. Both chose identity. The only joint proposal with better validation Exact was the 64-coordinate, L1 0.08 candidate: **+0.043 points at 8 bits** but one extra known Irrelevant at 10 bits. The single-precision fit gain admitted seven extra at 10 bits. Neither proposal was promoted. This does not prove that no robust weights exist. [All matched precision trials](wands-bge-multibit-cutoff-lp.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_multibit_cutoff_lp.py" --cache cache --model bge   --out "$P/wands-bge-multibit-cutoff-lp.json"
```

**Full WANDS final head.** On all 352 held-out queries, identity, the unbounded edit and the capped edit each returned **1,247 known Exact / 202 known Irrelevant** in the cross-encoder top ten. The unbounded arm changed four head memberships and the cap changed three. All changed heads swapped either a known Partial for a known Partial or an unjudged item for an unjudged item. The cap removes candidate churn, not measured final-head error on this benchmark. [Paired final-head replay and attribution](wands-bge-cutoff-tail-policy-heads.json).

### WANDS physical support pruning and a second reranker

**Support pruning.** Keep the stored signs and values of the 54-coordinate BGE scale edit. Rank its coordinates three ways: absolute stored change, signed mean contribution to the 72 fit Exact-vs-cutoff margins, or that signed contribution divided by its RMS effect on the 958 protected fit margins. The two contribution selectors use the local cosine Jacobian with the same straight-through rounding approximation as the fit. Try nested sizes 1, 2, 4, 8, 12, 16, 24, 32, 40, and all 54, and keep identity eligible. Decide on the 32 validation queries under the existing grade guardrails, then check up to three finalists from each selector in real ONNX. Test is untouched by the selector, and the full 54-weight replay must match its original result exactly.

**Pruning result.** Absolute change and mean fit repair contribution both selected LayerNorm scale coordinate **171**, keeping its original stored delta **+0.0346773**. The guard-drift-normalized selector chose four coordinates, **18, 49, 207, 293**. All three settings matched the full patch's **+0.043 Exact points** on physical validation; singleton and four swapped 33 and 27 candidates instead of 94. Held out, the singleton cut replacements **904 → 247** and had **+0.005 Exact points** (paired interval −0.002 to +0.013), +0.010 Partial points and seven fewer known Irrelevant slots. The four weights swapped 264 slots and gained **−0.007 Exact points** (interval touches zero), with eight fewer known Irrelevant slots. This isolates a lower-churn validation recipe, not a held-out Exact improvement. The physical sign/RMS controls and full matched-head results are reported below. [Pruning orders, exact edits and candidate replay](wands-bge-cutoff-prune.json).

**Frozen reranker swap.** Rebuild exactly the same 54-weight BGE and two-swap cap ranked lists. Before looking at reranker outputs, select a fixed 96-query WANDS held-out subset with a salted hash of normalized query text. Compare the same 500-candidate arms under the pinned MiniLM cross-encoder and a quantized export of [BAAI's BGE reranker base](https://huggingface.co/BAAI/bge-reranker-base). Both models get the same union and title fields and the same 96-token batching protocol. Compare each scorer only to its own identity; the logits are not comparable across scorers. No weights or caps are reselected in this audit.

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_cutoff_prune.py" --cache cache --model bge \
  --fit-report "$P/wands-bge-cutoff-lp.json" --out "$P/wands-bge-cutoff-prune.json"
PYTHONPATH=. python "$P/wands_cutoff_reranker_audit.py" --cache cache --model bge \
  --fit-report "$P/wands-bge-cutoff-lp.json" --cap-report "$P/wands-bge-cutoff-tail-policy.json" \
  --queries 96 --progress cache/wands-alt-head-audit-progress.json \
  --out "$P/wands-bge-alt-head-audit.json"
```

**Mechanism of the singleton.** Compare the real edited ONNX query encoder with two counterfactual decoders: keep the original symmetric row step, or update only the selected coordinate's code while freezing all other codes. Coordinate 171 was never the maximum-magnitude coordinate in the original or edited query vectors. It changed its int8 code in **247/352** queries, with **zero** changes to the adaptive row step and to every nonfocal raw output and int8 code on those queries. Both counterfactuals reproduced physical **ordered top-500 on all 352**. This is locality in encoded dimensions, not in query behavior: the physical patch still changed 247 candidate slots across the cohort. [Per-path replay and methods](wands-bge-scalar-quantization-paths.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_scalar_quantization_paths.py" --cache cache --model bge   --prune-report "$P/wands-bge-cutoff-prune.json" --out "$P/wands-bge-scalar-quantization-paths.json"
```

**Is the chosen direction special?** Physically reverse coordinate 171 and replay eight other coordinates whose fit activation RMS is nearest to 171, each at the same absolute dose in both directions. No control is chosen using test outcomes. The locked vs reversed sign had similar small Exact point estimates (**+0.005 and +0.005 points**), but the locked direction removed seven known Irrelevant candidate slots and the reverse added one. Seven of 16 RMS-matched controls had larger Exact point estimates than the locked edit, while all effects were small. These are descriptive comparisons across multiple controls, not promotion criteria. [All controls, signs, int8 row changes and paired intervals](wands-bge-cutoff-scalar-controls.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_cutoff_scalar_controls.py" --cache cache --model bge   --prune-report "$P/wands-bge-cutoff-prune.json" --out "$P/wands-bge-cutoff-scalar-controls.json"
```

**Which candidates can move?** For the focal-only int8 change, remove the common positive query normalization factor from the ranking comparison. In units of the old code norm, each document's score moves by at most the absolute code change times the maximum absolute document-axis value, divided by that norm. Any crossing must then start within twice that upper bound of the original kth score, apart from numerical ties. The diagnostic used float64 reference scores with 1e-6 slack and checked the restricted ideal update against real float32 retrieval. It reproduced physical top-500 membership on **352/352**, using a median **29** boundary candidates out of 42,994 (p90 83, max 294), and certified no membership change on **101** queries with zero observed violations. Baseline scores are computed exhaustively here; these counts are not a measured latency speedup. The audit does not guarantee rank order, and it does not apply when the edit changes other codes. [Boundary-band audit](wands-bge-scalar-boundary-band.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_scalar_boundary_band.py" --cache cache --model bge   --prune-report "$P/wands-bge-cutoff-prune.json" --out "$P/wands-bge-scalar-boundary-band.json"
```

**Pruned final heads.** Rebuild all arms and require an exact candidate-report match before reranking their common unions. Identity, full 54-weight, singleton, and four-weight arms all returned **1,243 known Exact / 205 known Irrelevant** on the 352 test queries. The full edit changed four head memberships; each pruned setting changed one. This is a separate paired score union from the earlier tail-cap replay, so its absolute baseline can differ. [Full paired head replay and changed-head attribution](wands-bge-cutoff-prune-heads.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_cutoff_prune.py" --cache cache --model bge   --fit-report "$P/wands-bge-cutoff-lp.json" --prune-report "$P/wands-bge-cutoff-prune.json"   --head-progress cache/wands-bge-prune-head-progress.json --out "$P/wands-bge-cutoff-prune-heads.json"
```

**Second-reranker result.** On the same 96 queries, MiniLM identity, unbounded and capped arms each produced **325 known Exact / 68 known Irrelevant**; BGE reranker base gave **275 / 53** per arm. Each scorer changed two unbounded heads and one capped head, but on disjoint queries between scorers. MiniLM's changes swapped a Partial for a Partial or an unjudged item for an unjudged item; BGE's two changes were both Partial-for-Partial. The two scorers disagree about which head changes, not about the lack of observed Exact or Irrelevant benefit in this cohort. These are measured comparisons with each reranker's own baseline, not a model-quality ranking or a new independent dataset. [Full paired audit and attribution](wands-bge-alt-head-audit.json).


### Tighter interval bound for the focal edit

The uniform band discards the sign of the move and treats every title as having the largest absolute coordinate. Instead, sort the frozen document axis once and divide it into 1, 4, 16 or 64 equal-population buckets (stable ties). Assign each title its bucket's coordinate minimum and maximum. For a signed query code move, use the corresponding endpoint for the score lower and upper bounds, with 1e-6 slack. The kth lower bound and kth upper bound enclose the new cutoff. A title whose lower score bound exceeds the upper cutoff is certainly in. A title whose upper score bound is below the lower cutoff is certainly out. Rescore only the remaining set at its exact coordinate and use the same deterministic tie order as the exhaustive reference.

| Buckets | Median ambiguous | P90 | Maximum | Physical top-500 sets recovered |
| ---: | ---: | ---: | ---: | ---: |
| Uniform absolute shift (prior) | 29 | 83 | 294 | 352/352 |
| 1 signed interval | 22 | 64 | 219 | 352/352 |
| 4 signed intervals | 5.5 | 19 | 61 | 352/352 |
| 16 signed intervals | 2 | 6 | 22 | 352/352 |
| 64 signed intervals | 1 | 3 | 12 | 352/352 |

At 64 buckets, 165 memberships were certified unchanged with zero observed certificate mismatches: either all ambiguous items fit in the remaining slots, or no slots remained. This is a post-selection membership audit on the same physical coordinate, not a new relevance result or a guarantee about rank order. The run still computes exhaustive baseline scores, bound arrays and a full ideal float64 reference for validation. Only the ambiguous set would need exact-coordinate score updates for membership; this does not establish a latency improvement. A sorted-stream follow-up tests whether these smaller sets actually save time.

[Interval results](wands-bge-scalar-interval-band.json)

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_scalar_boundary_band.py" --cache cache --model bge \
  --prune-report "$P/wands-bge-cutoff-prune.json" \
  --interval-out "$P/wands-bge-scalar-interval-band.json"
```


**Cached-stream timing control.** Sort baseline scores within each of the 64 buckets, merge prefixes to bracket the two cutoff scores, and use two binary searches per bucket to find the unambiguous and ambiguous items without a per-edit full scan. The stream variant again matched ideal and physical membership in **352/352** cases, with a median of **one** ambiguous item. That did **not** make it faster in the tested Python/NumPy implementation: cached update **1.01 ms** versus **0.93 ms** for vectorized exact update (p90: **1.31 vs 1.21 ms**); sorting the per-query streams took a further **4.45 ms** median. Operations were alternated in order across query rows. These are one offline run, not timings for encoding, baseline scoring, serving or a compiled implementation. Smaller rescoring sets alone do not establish value. [Timings and reference checks](wands-bge-scalar-interval-stream.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_scalar_interval_stream.py" --cache cache \
  --prune-report "$P/wands-bge-cutoff-prune.json" \
  --out "$P/wands-bge-scalar-interval-stream.json"
```

### Query intent routing for the locked WANDS scalar

A deployment scope could contain an edit without changing the weights again. [Mitchell et al.](https://proceedings.mlr.press/v162/mitchell22a.html) motivate routing model edits only where applicable; this pilot uses a fixed lexical switch and a physically altered checkpoint, **not** the SERAC architecture. The only edited parameter is the previously selected LayerNorm gain at coordinate 171, with the same exact stored delta. At inference the rule sees query text only. Outside scope, pass through the original ordered top 500. Apply the edited query encoder within scope; the document index and reranker do not change.

Candidate rules cover color, size, material, configuration, numeric expressions, any attribute and the complement. A rule needed at least 8 fit and 5 validation queries, no validation Exact loss or Irrelevant increase, bounded Partial and first-stage nDCG@10 losses (at most 0.25 points each), and a strict Exact or Irrelevant gain. Resolve ties by Exact, Irrelevant, replacements, coverage and rule name. The four-query configuration gate looked promising but was ineligible. “Any attribute” retained the unconditional +0.043-point validation Exact estimate with **10** replacement slots rather than **33**. Its final validation head was unchanged, so a separate final-head approval rule would deploy **identity**.

On the established 352-query held-out split, the gate routed **130** queries and preserved the other **222** ordered candidate lists exactly in the matched replay. It reduced replacements **247 → 111**, but known Irrelevant dropped by only **two** rather than seven for the unrestricted patch. Its Exact delta was **+0.00135 points** (paired 95% interval **−0.00501 to +0.00907**). Matched final reranking tied all arms at **1,249 Exact / 203 Irrelevant**; two gated and unrestricted head memberships changed without changing grade totals. These are within-union totals, not a comparison with absolute head totals in another replay. Re-encoding only the 130 in-scope queries, rather than the whole cohort, reproduced all 130 ordered lists and the raw vectors. In 2,000 draws matched for size and signed query-code shift, **90.5%** matched or beat the gate’s Exact change and **84.8%** matched or lowered its churn. These are descriptive random-gate controls, not p-values for a general population, and did not select the gate. The WANDS cohort has been reused and is not independent confirmation of the broader idea.

[Validation, physical route-only rebatching, random size/activation controls, exact coordinate, and matched reranks](wands-bge-scalar-intent-gate.json). A narrower gate can eliminate out-of-scope changes by construction, but there is still no evidence that this particular scope repairs more meaningful retrieval errors.

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/wands_scalar_intent_gate.py" --cache cache \
  --prune-report "$P/wands-bge-cutoff-prune.json" \
  --progress cache/wands-scalar-intent-gate-progress.json \
  --out "$P/wands-bge-scalar-intent-gate.json"
```


### Multilingual ESCI physical cutoff transfer

[Amazon ESCI](https://arxiv.org/abs/2206.06588) has graded shopping queries in Spanish and Japanese. Use the public small-version rows and an unmodified [multilingual E5 small encoder](https://arxiv.org/abs/2402.05672), pinned model and tokenizer hashes in the runner. For each locale, a deterministic hash selects **288** fit and **96** validation queries from the official train split, disjoint from **192** official test queries. The title-only indexes include products with judgments for these fixed queries to preserve known coverage: **14,817 Spanish** titles and **15,963 Japanese** titles. Judgment presence determines which titles are covered, not their relevance rank. Treat an unjudged outcome as not counted, not as a known Irrelevant. This is a controlled locale comparison; language, products, and query mix all differ. It is not a controlled test of translating the same query or a whole-catalog estimate.

For each locale, compute int8 exhaustive retrieval and mine up to three fitted Exact items from ranks **501–1,000**. The score at rank 500 defines the rival margin; it does not assign the rival a relevance label. Protect positive score margins for judged Exact and Substitute incumbents at ranks 450–500 against the rank-501 score. A fit-only signed derivative orders the support by absolute mean effect on the Exact repair margins. A linear program chooses signs and values to reduce missed-cutoff hinge loss under a fixed L1 budget, preserving 75% of each positive fit guard margin. Spanish supplied **118** repair pairs across **76** queries with **36** positive guards; Japanese supplied **136** pairs across **86** queries with **47** guards. Select widths and budgets using validation only, with physical verification of up to three proposed patches, an Exact gain and no higher mean known Irrelevant. The resulting physical patches edit **12** and **24** stored terminal LayerNorm scales, respectively. Only coordinate **146** overlaps, and it takes opposite signs. No titles were re-encoded with the patches.

| Test | Fit | Exact change (points, paired 95% interval) | Replaced candidate slots | Net known Irrelevant |
| --- | --- | ---: | ---: | ---: |
| Spanish | Spanish | +0.037 [−0.042, +0.137] | 951 | 0 |
| Spanish | Japanese | −0.002 [−0.080, +0.091] | 1,152 | +1 |
| Japanese | Japanese | +0.018 [−0.120, +0.174] | 1,327 | 0 |
| Japanese | Spanish | −0.067 [−0.169, 0.000] | 853 | +1 |

The Spanish patch also gained **+0.086 points** judged nDCG@500 on Spanish (paired interval **+0.013 to +0.167**). That is a small same-locale candidate-order gain, not a demonstrated final relevance gain. Both locale-fitted patches made small same-locale Exact point-estimate gains, but did not establish a gain on the other locale. [Candidate metrics, full fit and validation trials, exact weights](esci-multilingual-cutoff-lp.json). The matched final-head replay uses the same candidate unions and a frozen multilingual cross-encoder; it is not part of weight selection.

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_cutoff_lp.py" --cache cache --out "$P/esci-multilingual-cutoff-lp.json"
PYTHONPATH=. python "$P/esci_multilingual_cutoff_lp.py" --cache cache \
  --locked-report "$P/esci-multilingual-cutoff-lp.json" \
  --out "$P/esci-multilingual-cutoff-lp-heads.json"
```


**Spanish final-head replay (192/192).** The unmodified retriever and both physical patches were reranked by one frozen [multilingual mMARCO MiniLM cross-encoder](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825), scoring a matched candidate union per query. Every arm had **782 known Exact and 62 known Irrelevant**. Each edit changed three heads, all changes involving unjudged products. Across both edits there were **four** arm-query instances where a retrieval eviction let an existing candidate enter the head and **two** where a newly admitted item entered. One eviction was common to both patches. There was no net or per-query Exact/Irrelevant head change. This does not imply unchanged relevance, preferences, or user outcomes for the unjudged products. The Japanese replay also finished: all three matched arms tied at **866 known Exact / 41 known Irrelevant** on 192 queries. The Spanish-fit patch changed five Japanese heads, all by evicting an item and letting an existing candidate in. The Japanese-fit patch changed seven, five through admissions and two through evictions. All twelve arm-query transitions involved unjudged products; no named grade change was observed.

[Spanish and Japanese matched heads, candidates and attribution](esci-multilingual-cutoff-lp-heads.json). To replay only Spanish, add `--locale es` to the locked head command and use the Spanish output filename.

### Shared fit with two locale guards

Train on the same Spanish and Japanese fit pairs, with **half the repair objective weight per locale** and all protected incumbent constraints. Compare two support rankings at width 12, 24 and 48 and an L1 budget of 0.08, 0.24 or 0.48. The mean variant ranks absolute pooled mean gradient after normalizing each locale's mean vector. The agreement variant discards coordinates with opposite or zero signs, then ranks each survivor by the smaller absolute mean across locales. The pooled fitted directions had cosine **−0.040** with **201/384** same-sign coordinates; this is descriptive on the collected pairs, not a claim that the two languages intrinsically oppose each other. Each locale keeps its original document index.

One locale may improve Exact while the other ties, but neither may lose Exact, add a known Irrelevant, or drop Substitute/first-stage nDCG@10 beyond the established 0.25-point guard. Seven of 18 simulated proposals improved validation Exact in at least one locale, and **all seven** admitted more known Irrelevant products. There was no eligible physical patch to verify. The strongest mean-support trial showed a Spanish Exact gain of +0.105 points and a Japanese gain of +0.002 points, but added three and one known Irrelevant, respectively. Both selection modes therefore replay **unmodified checkpoints** and exactly match identity on both official test cohorts. These are rejection results; the held-out runs did not evaluate the disqualified candidates.

[All fit-selection diagnostics and both identity replays](esci-multilingual-joint-lp.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_joint_lp.py" --cache cache \
  --previous "$P/esci-multilingual-cutoff-lp.json" --out "$P/esci-multilingual-joint-lp.json"
```


**How stable are the fit directions?** Use the same fit queries and divide each locale into query-disjoint halves of **38**. Average multiple candidate-pair gradients within each query before estimating alignment. Across 1,000 repeated matched splits, median cosine was **+0.300 within Spanish**, **+0.094 within Japanese**, and **+0.012 across locales**, vs **−0.003** for a cross-locale coordinate shuffle. The descriptive 2.5th–97.5th percentiles were [0.038, 0.449], [−0.125, 0.266], [−0.226, 0.248] and [−0.101, 0.102], respectively. The full query-balanced cosine was +0.015 instead of the original pair-weighted −0.040. The direction appears weakly shared, not fundamentally opposed. Japanese fit estimates also have low within-locale repeatability; larger banks or more repeatable directions are worth testing before inferring a language effect. These split distributions are not independent confidence intervals. No test data or held-out result was used.

[All gradient diagnostics](esci-multilingual-gradient-stability.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_gradient_stability.py" --cache cache \
  --previous "$P/esci-multilingual-cutoff-lp.json" --out "$P/esci-multilingual-gradient-stability.json"
```


**Guard known Irrelevant outsiders directly.** The original shared LP only protected known useful incumbents. Add a second kind of fit constraint for up to three known Irrelevant titles per query at baseline ranks 501–625: retain at least 75% of the positive score gap between baseline rank 500 and each outsider, in the linearized fit. This added **43** Spanish and **21** Japanese positive margins on 33 and 18 queries. The mean-support method now selected **24 physical scales**, with validation Exact +0.047 and +0.0025 points and no added known Irrelevant. The sign-agreement method still selected identity.

With both patches locked, the new mean-support patch **lost Exact** on held-out Spanish (−0.021 points, paired interval −0.062 to 0.000) and Japanese (−0.053 points, −0.139 to 0.000). It removed one known Irrelevant in each locale and replaced **600 / 626** candidate slots, with no clear gain in judged nDCG@500. Explicit negative guards fixed the validation failure mechanism without delivering the desired held-out gain. Keep the unmodified default. [Validation trials, exact 24 coordinates and held-out metrics](esci-multilingual-joint-block-irrel-lp.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_joint_lp.py" --cache cache \
  --previous "$P/esci-multilingual-cutoff-lp.json" --protect-outside \
  --out "$P/esci-multilingual-joint-block-irrel-lp.json"
```


### One physical weight for a Spanish case

Mechanism test, not an efficacy estimate. In each locale's **fit** data, sort known Exact misses in retrieval ranks 501–560 by rank then deterministic fit-query ordinal. Try at most 16 near misses. On each one, put the target in the rank-500 slot and ask the frozen reranker whether it adds a known Exact in the top ten without adding a known Irrelevant. The tenth Spanish case passed; none of the first 16 Japanese cases passed this counterfactual. No official test query or label was used to pick a case or a weight.

For Spanish case 10, the exact target's baseline margin to rank 500 was **−0.000651**. Rank the top 32 final LayerNorm scale coordinates by the magnitude of their straight-through cosine-margin derivative. For each coordinate, test the sign that increases that derivative, at eight fixed float32 doses from 0.002 to 0.16. Exact int8 candidate replay simulated **256** proposals; **58** brought the target inside 500. Rank those by known Exact and Substitute removals, known Irrelevant arrivals, candidate replacements, then smaller absolute dose and coordinate. The first physical candidate at coordinate 93 entered retrieval but did not improve known final-head grades in its matched pair comparison. The second stored edit, coordinate **356** of `encoder.layer.11.output.LayerNorm.weight`, exact delta **−0.06400001049**, moved the target **547 → 490 → 3**. It replaced 10 slots in the fitted query without removing a known Exact/Substitute or admitting a known Irrelevant. The unpatched fit-batch and isolated query had identical candidate membership but different order, so both physical arms were verified on the same isolated query batch.

The sign-reversed checkpoint keeps the target out. Against the original rank-500 item, the margin moves from −0.000651 to **+0.000201** at the chosen sign and **−0.001500** when reversed. In the original two-arm rerank union the edit changed the known head from 4 Exact / 3 Irrelevant to 5 Exact / 2 Irrelevant. When including the reverse-sign control in the cross-encoder score union, it still adds an Exact and reaches final rank 3, but known Irrelevant counts are **2 in both arms**. Absolute head totals depend on the batch context, so only compare arms within the same score union.

**Stronger reranker batching control.** Add the other physical proposal (coordinate 93) to one common scoring union with identity, locked edit and reverse sign. On that union all four arms had **5 known Exact / 2 Irrelevant**. The two positive proposals put the target at final rank **2**, replacing another Exact. Score each query–product pair separately to remove any dependence on its batch companions: every arm now has **4 Exact / 3 Irrelevant**, and both positive proposals put the target at final rank **3**. The target-level repair survives both controls; the original net head-grade improvement does not. The experiment also cannot distinguish coordinate 356 from 93 as the uniquely useful edit. This is why the experiment reports target identity and aggregate grade deltas separately. [All-proposal and isolated-score comparison](esci-multilingual-scalar-controls-isolated.json).

Unconditionally applying the chosen edit to the 192 unrelated official Spanish test queries changed only the focal raw output dimension and its int8 code (on **182** queries); no other code and no quantizer step changed. Nonetheless **166** top-500 sets changed, with **621** replaced slots (lowest to highest focal-response quartile: **35, 98, 154, 334**). Candidate Exact was +0.084 points (paired interval **−0.018 to +0.220**), not a reliable gain. The physical edit is local in parameter space and encoded dimensions, not local in ranking behavior.

[Exact selection and collateral](esci-multilingual-scalar-case.json) · [Physical sign reversal and activation quartiles](esci-multilingual-scalar-controls.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_scalar_case.py" --cache cache --out "$P/esci-multilingual-scalar-case.json"
PYTHONPATH=. python "$P/esci_multilingual_scalar_controls.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-multilingual-scalar-controls.json"
PYTHONPATH=. python "$P/esci_multilingual_scalar_controls.py" --cache cache --all-proposals \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-multilingual-scalar-controls-isolated.json"
```

### Reranker precision and batch stability

Rerun the locked Spanish scalar case with **exactly the same candidate sets** for identity, both positive trials and the sign reversal. Score the union of **526** pairs twice, once in the normal length-sorted batches and once with every pair isolated. Compare results within each pinned official mMARCO-MiniLM ONNX export. The exported graphs differ; this comparison tests the observed dependence on batch companions, not the internal cause of every difference.

| Scorer | Pairs moving more than 0.001 logits | Median / p95 / max absolute score drift | Arms with changed top-ten membership |
| --- | ---: | ---: | ---: |
| Dynamic int8 | 526/526 | 0.204 / 0.596 / 1.341 | 4/4 |
| FP32 | 0/526 | 0 / 0 / 0 | 0/4 |

Under FP32, both positive physical edits recover the target at rerank rank **3** in both scoring modes, but all four arms tie at **4 known Exact / 3 known Irrelevant**. The target-level repair survives; an aggregate quality claim does not. One isolated case does not establish that other queries or optimized runtimes will be identical. For comparative experiments, use one common score union across arms and verify small gains with an isolated or FP32 control.

[Summary statistics and four-arm head results](esci-multilingual-reranker-batch-audit.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_reranker_batch_audit.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-multilingual-reranker-batch-audit.json"
```


**Change the batch neighbor, not the focal pair.** To distinguish companion effects from padding and position changes, hold the focal query–product token IDs, segment IDs, attention mask, first-row position, and **96-token padded width** exactly fixed. Test the focal pair alone, duplicate it, then pair it with 16 titles drawn at fixed rank intervals from the unedited top 500. Duplication left its score unchanged; swapping the companion produced a **0.907-logit range** in native dynamic int8 while FP32 returned **the exact same focal score** in all 18 conditions. The int8 graph contains 98 `DynamicQuantizeLinear` nodes, and the three traced activation scales change. Exposing the scale outputs did not change any measured logit. [ONNX defines this operator](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html) using the input tensor’s min and max to compute a scalar scale. This supports a batch-wide activation range mechanism, not an attribution of the full logit difference to any one layer. [Fixed-padding observations](esci-mmarco-neighbor-control.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_mmarco_neighbor_control.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-mmarco-neighbor-control.json"
```

### Rebuild the title tower for the locked Spanish scalar

Re-encode all **14,817** Spanish product titles with the same stored scale-356 change and original batching and tokenization, then apply the same rowwise quantization and normalization. The physical rebuild changed **14,811** normalized title vectors. Compare identity, query-only, title-only, and both towers; query-only exactly reproduced the prior locked held-out candidate report.

| Arm | Fitted target retrieval rank | Fitted FP32 rerank rank | Test top-500 sets changed | Slots replaced | Test Exact recall@500 change, points (paired interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identity | 547 | Outside | 0 | 0 | 0 |
| Query only | 490 | 3 | 166 / 192 | 621 | +0.084 (−0.018, +0.220) |
| Titles only | 476 | 3 | 187 / 192 | 757 | +0.146 (+0.022, +0.292) |
| Both | 438 | 3 | 191 / 192 | 1,103 | +0.146 (+0.022, +0.292) |

Fitted grades remained **4 known Exact / 3 Irrelevant** in all four arms under the same FP32 score union. Fix the comparator at the original rank-500 title. The margin started at **−0.000651**; the query edit contributed **+0.000852**, the title rebuild **+0.001114**, and the interaction **−0.000231**. Both moved the fixed margin to **+0.001085**, and the new moving-cutoff margin was **+0.000917**. This case's title effect is stronger than its query effect, and the effects do not add exactly.

The 192 official test queries were held out from edit selection but reused across this project. The small Exact gain is descriptive; the paired interval is not adjusted for comparing arms and does not imply improvement on a new population. All three edits removed one known Irrelevant over the whole cohort, while the intervals for judged nDCG@500 cross zero. Do not infer a final-head improvement from candidate recall. The [full matched FP32 replay](#matched-fp32-heads-for-the-spanish-scalar) shows no net known Exact or Irrelevant improvement.

[Four-arm candidate and fitted results](esci-multilingual-scalar-reindex.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_scalar_reindex.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-multilingual-scalar-reindex.json"
# Optional: score the official tests without changing the locked candidate report.
PYTHONPATH=. python "$P/esci_multilingual_scalar_reindex.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-multilingual-scalar-reindex.json" \
  --head-out "$P/esci-multilingual-scalar-reindex-heads.json"
```

### Fresh Spanish queries on the same index

Use the next **384** official test queries after the locked 192 and verify no normalized query overlaps fit, validation, or the previous test. Keep exactly the same candidate pools' source index of **14,817** titles, and project the fresh judgments to it. Eligibility requires two in-index judgments including at least one known Exact, with no use of ranks, scores, or edit outcomes. **59** queries qualify. Only **491/1,899** known judgments and **216/895** known Exact pairs on the eligible rows are in that index, so this tests a conditional subset, not the full new query distribution. Recall denominators here include only judged products present in the index.

All four physical arms tied in Exact and Substitute recall@500 and mean known Irrelevant. The both-tower edit still changed **57 of 59** top-500 sets and **345 slots** (query only: 50 and 209; title only: 56 and 221). Judged nDCG@500 changes are small with intervals crossing zero. This independently sampled query slice did not confirm the original small candidate recall gain. The next confirmation should add judgment coverage while freezing the same expanded index across all comparison arms.

[Fresh fixed-index four-arm results](esci-multilingual-scalar-fresh.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_scalar_fresh.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-multilingual-scalar-fresh.json"
```

### Matched precision replay on two locales

Replay both locked locale-fit patches (Spanish 12 and Japanese 24 weights, not the single scalar) on identical candidate unions using both official mMARCO ONNX exports. The deterministic hash sample selects **32 queries per locale** without outcomes. Separately, the stress slice selects all previously observed int8 membership-change queries (**5 ES, 12 JP**), and overlaps the fixed sample by one per locale. These are subsets of the previously used official cohorts, not independent tests.

| Fixed sample | Int8 known Exact / Irrelevant | FP32 known Exact / Irrelevant |
| --- | ---: | ---: |
| Spanish, all arms | 120 / 15 | 121 / 15 |
| Japanese, all arms | 155 / 7 | 154 / 8 |

Compare edits against identity **within** each scorer and query, not across scorer totals. No edit added a known Exact or changed known Irrelevant totals on either fixed sample. Stress was also flat except for Spanish-fit under FP32 on Japanese: **25 vs 24 known Exact**, **2 Irrelevant** in both arms. This is one result on 12 deliberately selected queries, with a paired interval from zero to +0.25 Exact per query. The int8 version of that same slice tied at 23 Exact / 2 Irrelevant. This sensitivity does not make the edit a reliable transfer result; it is a case to inspect, not a benchmark-wide improvement.

[Paired grades, head changes and intervals by scorer and slice](esci-multilingual-fp32-replay.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_fp32_replay.py" --cache cache \
  --locked "$P/esci-multilingual-cutoff-lp.json" --quantized-heads "$P/esci-multilingual-cutoff-lp-heads.json" \
  --out "$P/esci-multilingual-fp32-replay.json"
```

**What created the isolated FP32 gain?** The Spanish-fit patch did not retrieve any additional Exact on that Japanese query. It swapped two candidates, including the original rank-500 unjudged item that both scorers had placed in the original head. FP32 filled the vacated slot with a known Exact that was already at retrieval rank **8** before and after the edit. Int8 instead promoted an unjudged incumbent (retrieval rank **442 → 456**). Same eviction, different replacement. This is a post-hoc explanation of the lone observed grade change, not a new effectiveness estimate. [Matched attribution](esci-multilingual-fp32-attribution.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_fp32_replay.py" --cache cache \
  --locked "$P/esci-multilingual-cutoff-lp.json" --quantized-heads "$P/esci-multilingual-cutoff-lp-heads.json" \
  --out "$P/esci-multilingual-fp32-replay.json" --explain-grade-out "$P/esci-multilingual-fp32-attribution.json"
```

### Fresh Spanish queries with an expanded catalog

Take the first **192** queries after the original official test window (the first half of the fixed-index check above). Add every available judged title from that window regardless of grade. Keep original product rows and vectors fixed within their respective unmodified and edited towers; physically encode the **4,862** additions in both towers with the original model settings. This yields **19,679** identical candidates across arms and in-index coverage of **all 5,253 available judgments**, including **2,333 Exact**. For this same window just 24 queries passed the earlier frozen-index coverage rule; all 192 now pass. No edit, branch, threshold, or query was picked using these outcomes. This is intentionally a judgment-covered benchmark catalog, not a production inventory.

| Arm | Top-500 sets changed | Slots replaced | Exact recall change, points (paired interval) | Substitute change, points |
| --- | ---: | ---: | ---: | ---: |
| Query only | 168 / 192 | 673 | +0.034 (−0.092, +0.195) | −0.082 |
| Titles only | 190 / 192 | 775 | +0.034 (−0.092, +0.195) | −0.059 |
| Both | 192 / 192 | 1,160 | +0.062 (−0.095, +0.269) | −0.059 |

All judged nDCG@500 intervals cross zero, and none of the candidate Exact gains are clear. Query-only and both respectively removed two and one known Irrelevant over 192 queries. Improving judgment coverage did not make the apparent single-weight benefit reliable. Compare these arms on the shared expanded catalog; changes across the original and expanded experiments also reflect different considered queries and denominators.

[Expanded-catalog paired results](esci-multilingual-scalar-fresh-union.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_scalar_fresh.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --union --count 192 \
  --out "$P/esci-multilingual-scalar-fresh-union.json"
```

### Grade flow and fixed caps on the fresh catalog

For every tower arm on the **same locked expanded catalog**, count entering and departing known grades and keep unjudged products separate. The both-tower arm admitted **1,154 unjudged, 2 Exact, 2 Substitute, 1 Complement and 1 Irrelevant** out of 1,160 arrivals; it removed **1,153 unjudged, 2 Exact, 3 Substitute and 2 Irrelevant**. Median new retrieval position of arrivals was **489**; median original position of departures was **495**. Equal counts of Exact entering and leaving can still change macro recall because each query has a different number of relevant judgments. Full coverage of *available published judgments* does not mean most changed products have labels.

As a descriptive guardrail comparison, test fixed caps of one, two and four replacements per query. Use the highest-ranked edited arrivals and remove the last-ranked original items among planned drops; preserve 500 slots and do not evaluate the synthetic ordering. Do not select a cap on these test outcomes. For both towers, one swap cuts 1,160 replacements to **192**, still changes every list, and gives **+0.034 Exact recall points** (paired interval **−0.092 to +0.195**). In the query-only and title-only arms, the same one-slot cap removed one known Exact and admitted none; each has **−0.031 points** in macro Exact. Low churn alone is not a relevance guard. Selecting pairs with stronger evidence on both the new entrant and the old item is the next test, not an established improvement.

[All grade flows, rank percentiles and paired cap metrics](esci-multilingual-scalar-fresh-union-audit.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_scalar_fresh.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --union --count 192 \
  --out "$P/esci-multilingual-scalar-fresh-union.json" \
  --audit-out "$P/esci-multilingual-scalar-fresh-union-audit.json"
```

### Matched FP32 heads for the Spanish scalar

Rerank one common candidate union per query under the pinned FP32 checkpoint. No edits or caps are selected in this test. Use all **192** original official queries and, separately, an outcome-free **32-query hash sample** from the fresh 19,679-title index. Compare only matched arms on the same query and catalog.

| Arm | Original 192 heads changed | Original known Exact / Irrelevant | Fresh 32 heads changed | Fresh known Exact / Irrelevant |
| --- | ---: | ---: | ---: | ---: |
| Unmodified | 0 | 779 / 68 | 0 | 144 / 14 |
| Query only | 2 | 779 / 68 | 0 | 144 / 14 |
| Titles only | 3 | 779 / 68 | 0 | 144 / 14 |
| Both | 4 | 779 / 68 | 1 | 144 / 14 |

The other known-grade difference is real but concentrated: the both-tower model put **two new known Substitutes** into the same original head, from retrieval ranks **485 and 472**, replacing unjudged items. Each isolated tower added one Substitute on that same query. The both-tower paired interval is **[0, +0.03125] Substitute per query**; fresh had no measured grade change in any arm. The original result shows which kind of admission the downstream scorer could use, not a broadly replicated improvement. Unjudged swaps could help or hurt, so they are not counted as irrelevant or as quality-neutral.

[Original heads](esci-multilingual-scalar-reindex-heads.json) · [Fresh heads](esci-multilingual-scalar-fresh-union-heads.json) · [Paired flow and admission/eviction counts](esci-multilingual-scalar-head-grade-flow.json).

```bash
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/esci_multilingual_scalar_reindex.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --out "$P/esci-multilingual-scalar-reindex.json" \
  --head-out "$P/esci-multilingual-scalar-reindex-heads.json"
PYTHONPATH=. python "$P/esci_multilingual_scalar_fresh.py" --cache cache \
  --locked "$P/esci-multilingual-scalar-case.json" --union --count 192 \
  --out "$P/esci-multilingual-scalar-fresh-union.json" --head-out "$P/esci-multilingual-scalar-fresh-union-heads.json"
PYTHONPATH=. python "$P/esci_scalar_head_grade_flow.py" \
  --official "$P/esci-multilingual-scalar-reindex-heads.json" --fresh "$P/esci-multilingual-scalar-fresh-union-heads.json" \
  --out "$P/esci-multilingual-scalar-head-grade-flow.json"
```
