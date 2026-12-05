# Retrieval Boundary Bench

Can a relevance model improve **which documents** reach a downstream ranker, not just their order? This benchmark retrieves 2,000 documents and holds the candidate budget at 500. It tests whether pairwise training focused on the cutoff yields better swaps than ordinary pairwise training.

[Trained retriever results](results/ADAPTER_RESULTS.md) · [Fixed-pool swap results and plot](results/RESULTS.md) · [Run manifest](results/manifest.json)

## Research log

**Current conclusion (December 5, 2026, Pacific):** a physical one-weight edit can fix a specific product-search miss and get the item into the final top ten. That local repair has not turned into a reliable improvement across new queries or catalogs. Keep the pretrained model as the default. The next comparison worth running is a bounded admission/eviction policy that checks both products with a stable downstream scorer and preserves the original set when the evidence is weak.

| Track | What we tried and what we learned | Evidence and reproduction |
| --- | --- | --- |
| **2,000 → 500 candidate selection** | Compared ordinary pairwise training, cutoff-mined pairs, grade-weighted pairs, and mixtures. Missed-pair training alone hurt full-corpus retrieval on NFCorpus. A 25-swap tail budget gave small gains there, but did not establish a production improvement. | [Full retrieval](results/ADAPTER_RESULTS.md) · [Swap budgets](results/RESULTS.md) · [Pair mixture sweep](results/mixed/RESULTS.md) |
| **Direct checkpoint edits** | Searched physical gain and bias changes in frozen BGE/E5 checkpoints. Selected edits raised candidate set gain on NFCorpus but lowered first-stage nDCG@10 without a clear downstream gain. Later studies tested projection, distillation, and transfer. | [First checkpoint sweeps](results/weight_edit/RESULTS.md) · [Weight lab](results/weight_lab/PROGRESS.md) |
| **Reranker-aware relevance** | Evaluated how many candidate improvements a downstream scorer could actually use, with learned selectors, guardrails, oracles, and independent domain tests. A candidate gain is not a final-head gain. The oracle uses labels and is only a ceiling. | [Ranker-aware tests](results/ranker_followup/PROGRESS.md) · [Cross-encoder and ArguAna expansion](results/ranker_expansion/PROGRESS.md) |
| **Retail transfer: public ESCI and WANDS** | Expanded from broad document retrieval to product judgments that distinguish Exact, Substitute, and Irrelevant. Compared attribute-conflict rules, relevance gates, and learned admission; tested whether they survive unseen queries and a changed product index. | [Retail overview](experiments/RETAIL_STATUS.md) · [Transfer protocol](results/semantic_relevance/TRANSFER_PROTOCOL.md) · [Attribute conflicts](results/attribute_conflicts/PROGRESS.md) · [Gate fusion](results/gate_fusion/PROGRESS.md) · [WANDS](results/wands_transfer/PROGRESS.md) |
| **Activation and ablation controls** | Traced query tokens and attention, swapped activations between examples, and masked layers, heads, or channels. Some masks changed the target behavior, but gains on authored examples did not reliably transfer to natural queries. Rebuilding both towers reversed one apparent query-side gain. | [Traces, masking, reindex controls, and commands](experiments/activation_ablation/README.md) |
| **Sparse, physical product-search edits** | Tested one-token-row edits, quantization-aware LayerNorm edits, and subsets of four learned coordinates. A single scalar admitted three judged Exact items and evicted one on the original index; one reached the final top ten. The full 256-query original replay confirmed **+1 known Exact** and no additional known Irrelevant, with uncertainty touching zero. On 96 new queries with covered judgments the reranked top tens tied identity at **369 known Exact / 59 known Irrelevant**. | [Weight selection methods](experiments/single_result_edit/SELECTION.md) · [Exact coordinates and deltas](experiments/single_result_edit/selection-records.json) · [Original 256-query replay](experiments/activation_ablation/minilm-scale-small-coalitions-original-all-head.json) · [Fresh full-head replay](experiments/activation_ablation/minilm-scale-small-coalitions-coverage-union-qat-head.json) |
| **Low-churn deployment guard** | Let the scalar replace at most one slot from the original ranks 501–520. The permissive variant cut fresh replacements from **344 to 69**, but recovered no additional Exact matches. Validation chose identity. | [One-slot logic](experiments/activation_ablation/esci_single_scalar_tail_gate.py) · [Validation and both test cohorts](experiments/activation_ablation/minilm-scale-singleton-one-slot-union.json) |
| **Explicit incumbent-margin protection** | Fit a linear program on 10 judged repair pairs and 221 incumbent margins. Validation picked 16 physical stored changes with no predicted fit-floor violations; the edit gained **zero** Exact or Substitute recall on each held-out cohort and moved 274 original / 94 fresh slots. The unguarded arm chose identity. | [Method and reproduction](experiments/quantized_weight_edit/README.md#protected-boundary-margins-with-a-sparse-linear-program) · [Trials, exact weights, and held-out metrics](experiments/quantized_weight_edit/minilm-protected-boundary-lp-v2.json) |
| **Static vs refreshed judged negatives** | Widening the fit windows yielded **134 pairs on 86 queries**. Refresh changed only one negative in the chosen 8-weight edit (up to three at any one trial); the static control chose nine weights. Both improved validation Exact by **0.087** points but gained **0.000** on both held-out cohorts. Each admitted one more known Irrelevant per cohort. Neither changed a single final top-ten membership across the **352** held-out queries. | [Method and reproduction](experiments/quantized_weight_edit/README.md#matched-static-versus-refreshed-fit-negatives) · [Exact weights and candidate results](experiments/quantized_weight_edit/minilm-static-vs-refreshed-margin-lp.json) · [Final-head replay](experiments/quantized_weight_edit/minilm-static-vs-refreshed-margin-lp-heads.json) |
| **Actual score cutoff vs judged proxy** | Used the product at rank 500 as a score threshold, without assuming its grade. Static and refreshed cutoff both chose the **same 8 weights** before any refresh. Compared with judged-pair controls, the cutoff had lower original churn and did not add a known Irrelevant, but added **zero** held-out Exact or Substitute recall. | [Method and reproduction](experiments/quantized_weight_edit/README.md#actual-cutoff-versus-a-judged-proxy) · [Four matched arms and exact weights](experiments/quantized_weight_edit/minilm-actual-vs-judged-cutoff-lp.json) |
| **Soft rank over a fixed cutoff shoulder** | Smoothed rank against baseline ranks 400–1,000 instead of using one competitor. The 16-weight patch tied the four controls on validation Exact, but added **zero** held-out Exact or Substitute recall. It replaced **326 original / 124 fresh** slots, more than any matched control, and added one original known Irrelevant. | [Method and reproduction](experiments/quantized_weight_edit/README.md#soft-rank-over-a-fixed-cutoff-shoulder) · [Five matched arms with exact weights](experiments/quantized_weight_edit/minilm-soft-rank-crossing-lp.json) |
| **Larger fit bank, same candidate index** | Relaxed the weak-judgment prerequisite and added off-split training queries, expanding the fit bank **134 → 575** Exact misses. The largest bank selected **34 weights**. Its original Exact gain of **+0.056** points had an interval touching zero; fresh Exact was unchanged. It added two original and one fresh known Irrelevant. A third fixed-index window also tied baseline in Exact recall and **105 Exact / 16 Irrelevant** final slots. The half bank improved one original final list by **evicting an Irrelevant at retrieval rank 499**, letting an Exact already at rank 109 enter the head. The full bank’s newly retrieved Exact replaced another Exact. | [Method and reproduction](experiments/quantized_weight_edit/README.md#expanded-fit-bank-on-the-same-catalog) · [Four nested banks and exact weights](experiments/quantized_weight_edit/minilm-expanded-fit-bank-lp.json) · [Third-window audit](experiments/quantized_weight_edit/minilm-expanded-fit-bank-lp-audit.json) · [Original and fresh head replay](experiments/quantized_weight_edit/minilm-expanded-fit-bank-lp-heads.json) · [Attribution of changed heads](experiments/quantized_weight_edit/minilm-expanded-fit-bank-head-attribution.json) |
| **Counting protected cutoff crossings** | Replaced mean fit hinge slack with a count of predicted crossings on the same 575 misses. The widest mixed-integer incumbent cleared **six** predicted fit margins versus **zero** for the matched hinge proposal, but every simulated validation Exact gain added a known Irrelevant. Validation chose identity. Lowering the score margin chose **13 weights**, preserving the small original +0.056 Exact point estimate with **214** rather than 525 replacements and no extra judged Irrelevant; fresh Exact stayed flat. Full replay found **no net Exact or Irrelevant change** on any cohort: the 13-weight edit retrieved the same Exact as the 34-weight edit, but this replaced another Exact in the head. | [Method and reproduction](experiments/quantized_weight_edit/README.md#count-predicted-rank-crossings-instead-of-reducing-mean-slack) · [Strict-margin diagnostics](experiments/quantized_weight_edit/minilm-count-crossings-lp.json) · [Margin sensitivity and exact weights](experiments/quantized_weight_edit/minilm-cutoff-reserve-sensitivity.json) · [Three final-head tests](experiments/quantized_weight_edit/minilm-cutoff-reserve-sensitivity-heads.json) · [Changed-head attribution](experiments/quantized_weight_edit/minilm-cutoff-reserve-sensitivity-attribution.json) |
| **Fit-only utility of admissions and evictions** | Of **119** judged Exact misses at ranks 501–560, only **four** improved the fit reranker head in a controlled insertion; of **84** near-cutoff known Irrelevant incumbents, only **three** had beneficial removals. Fivefold weighting helped neither arm’s held-out Exact recall over rank-matched zero-gain controls. Matched reranking confirmed **no net Exact or Irrelevant change** on either cohort. | [Method and reproduction](experiments/quantized_weight_edit/README.md#downstream-aware-fit-weights-admitting-positives-and-evicting-negatives) · [Fit audits, validation and exact weights](experiments/quantized_weight_edit/minilm-cutoff-downstream-weighted-lp.json) · [Final-head replay](experiments/quantized_weight_edit/minilm-cutoff-downstream-weighted-heads.json) |
| **Actual cutoff on WANDS, plus a tail cap** | Tested BGE and E5 on the same 42,994-title catalog. Three of four policies selected identity; BGE admission selected **54 scales** and gained **+0.041** held-out Exact points (interval crosses zero). A validation-chosen two-swap cap kept essentially the same estimate and reduced replacements **904 → 590**. At 6-bit the estimate turned slightly negative; head-based validation and grouped-precision training both chose identity. All three policies tied at **1,247 Exact / 202 Irrelevant** on the full matched test rerank. | [Method and reproduction](experiments/quantized_weight_edit/README.md#wands-actual-cutoff-and-two-swap-cap) · [BGE](experiments/quantized_weight_edit/wands-bge-cutoff-lp.json) · [E5](experiments/quantized_weight_edit/wands-e5-cutoff-lp.json) · [Tail cap](experiments/quantized_weight_edit/wands-bge-cutoff-tail-policy.json) · [Precision sensitivity](experiments/quantized_weight_edit/wands-bge-cutoff-precision-audit.json) · [Head-based validation](experiments/quantized_weight_edit/wands-bge-head-validation-cap.json) · [Grouped precision fit](experiments/quantized_weight_edit/wands-bge-multibit-cutoff-lp.json) · [Full matched heads](experiments/quantized_weight_edit/wands-bge-cutoff-tail-policy-heads.json) |
| **Pruning the WANDS BGE patch** | Absolute size and fit contribution selected the same **single scale, coordinate 171**. It tied the 54-weight patch on validation Exact with 33 instead of 94 replacements. Held-out replacements fell **904 → 247**, but Exact fell from a small +0.041-point estimate to **+0.005**, with uncertainty crossing zero. The four-scale guard-drift selector did not improve Exact. Coordinate 171 moved only its own int8 code, on 247/352 rows; this reproduced all ordered candidate lists. Seven of 16 activation-matched scalar controls had larger Exact point estimates. A score-boundary audit re-created all physical top-500 sets from a median 29 boundary candidates after exhaustive baseline scoring. All pruned arms tied identity on Exact and Irrelevant after reranking. | [Method and reproduction](experiments/quantized_weight_edit/README.md#wands-physical-support-pruning-and-a-second-reranker) · [Exact coordinates and replays](experiments/quantized_weight_edit/wands-bge-cutoff-prune.json) · [Quantization mechanism](experiments/quantized_weight_edit/wands-bge-scalar-quantization-paths.json) · [Physical sign/RMS controls](experiments/quantized_weight_edit/wands-bge-cutoff-scalar-controls.json) · [Boundary-band audit](experiments/quantized_weight_edit/wands-bge-scalar-boundary-band.json) · [Pruned final heads](experiments/quantized_weight_edit/wands-bge-cutoff-prune-heads.json) |
| **Tighter audit of a one-weight edit** | Split the edited document axis into fixed score intervals. On the 42,994-title index, 64 intervals reduced the median ambiguous set **29 → 1** (p90: **83 → 3**) and reproduced every physical top-500 set on **352** queries. A cached-stream prototype also matched all 352 sets, but was slower than vectorized exact recomputation in one offline CPU run. | [Bound and reproduction](experiments/quantized_weight_edit/README.md#tighter-interval-bound-for-the-focal-edit) · [All four bucket budgets](experiments/quantized_weight_edit/wands-bge-scalar-interval-band.json) · [Stream timing control](experiments/quantized_weight_edit/wands-bge-scalar-interval-stream.json) |
| **Scope a one-weight edit to product attributes** | A query-only rule routed explicit color, material, dimensions, configuration, or numbers to the same edited model. On 352 held-out WANDS queries, it left the other **222** candidate lists untouched and cut replacements **247 → 111**. Its Exact estimate was **+0.001 points** (interval crosses zero); final grades tied identity at **1,249 Exact / 203 Irrelevant**. The validation head guard did not approve it. | [Selection, controls and reproduction](experiments/quantized_weight_edit/README.md#query-intent-routing-for-the-locked-wands-scalar) · [Candidate and matched reranker results](experiments/quantized_weight_edit/wands-bge-scalar-intent-gate.json) |
| **Second WANDS reranker, identical candidates** | On a fixed 96-query subset, MiniLM and BGE reranker base each changed two unbounded heads and one capped head. The changed queries were disjoint between scorers, but **neither scorer changed known Exact or Irrelevant totals**. | [Method and reproduction](experiments/quantized_weight_edit/README.md#wands-physical-support-pruning-and-a-second-reranker) · [Paired results and attribution](experiments/quantized_weight_edit/wands-bge-alt-head-audit.json) |
| **Spanish and Japanese ESCI transfer** | On separate title indexes, multilingual E5 selected **12** Spanish-fit and **24** Japanese-fit scales. Same-locale Exact gains were only **+0.037** and **+0.018 points**, with intervals crossing zero. Neither edit improved Exact on the other locale. The Spanish-fit edit improved judged nDCG@500 slightly on Spanish, but replaced **951** candidate slots. Matched final reranks tied identity at **782 known Exact / 62 Irrelevant** in Spanish and **866 / 41** in Japanese. Every changed final-head item was unjudged. | [Methods and reproduction](experiments/quantized_weight_edit/README.md#multilingual-esci-physical-cutoff-transfer) · [Four transfers and stored weights](experiments/quantized_weight_edit/esci-multilingual-cutoff-lp.json) · [Both matched final-head replays](experiments/quantized_weight_edit/esci-multilingual-cutoff-lp-heads.json) |
| **Joint Spanish and Japanese fit** | Shared fitting with equal repair-objective weight per locale picked **identity**. Seven of 18 proposals gave a validation Exact gain on at least one locale, but every one added a known Irrelevant. Restricting support to coordinates with agreed signs did not fix this. Fit directions were more repeatable within Spanish than across locales. Guarding against Irrelevant arrivals made a 24-weight patch pass validation, but it lost Exact on both held-out sets. | [Joint protocol](experiments/quantized_weight_edit/README.md#shared-fit-with-two-locale-guards) · [All validation and test results](experiments/quantized_weight_edit/esci-multilingual-joint-lp.json) · [Fit-only gradient stability](experiments/quantized_weight_edit/esci-multilingual-gradient-stability.json) · [Irrelevant-arrival guards](experiments/quantized_weight_edit/esci-multilingual-joint-block-irrel-lp.json) |
| **One physical scale for a Spanish Exact miss** | On a fitted case, adjusting multilingual E5 coordinate **356** moved one Exact product **547 → 490 → final rank 2–3**. Reversing the stored sign did not admit it. The target’s recovery survived alternative batching, but the **net head-grade gain did not**. The edit still replaced **621** slots across 166 of 192 unrelated test queries, despite only changing one raw embedding dimension. Candidate Exact was **+0.084 points** with an interval crossing zero. No matching repair was found in the first 16 Japanese cases screened. | [Selection and repro](experiments/quantized_weight_edit/README.md#one-physical-weight-for-a-spanish-case) · [Exact weight and collateral audit](experiments/quantized_weight_edit/esci-multilingual-scalar-case.json) · [Sign and activation controls](experiments/quantized_weight_edit/esci-multilingual-scalar-controls.json) · [All proposals and pair-isolated scores](experiments/quantized_weight_edit/esci-multilingual-scalar-controls-isolated.json) |
| **Reranker precision and batch stability** | On the same 526 fitted query–product pairs, dynamic int8 scores moved a median **0.204 logits** when pairs were scored individually rather than in batches; all four final heads changed. The pinned FP32 export’s outputs matched exactly across the two modes. Both positive scalar edits recovered the target at final rank 3 under FP32, with **no net known head-grade improvement**. With fixed padding and identical focal inputs, changing just the batch companion still moved its int8 score by **0.907 logits** across controls. This is one-case evidence, not a universal quantization result. | [Batch audit and reproduction](experiments/quantized_weight_edit/README.md#reranker-precision-and-batch-stability) · [Paired scores and grade outcomes](experiments/quantized_weight_edit/esci-multilingual-reranker-batch-audit.json) · [Fixed-padding companion control](experiments/quantized_weight_edit/esci-mmarco-neighbor-control.json) |
| **Matched FP32 across Spanish and Japanese** | Both learned edits tied baseline Exact and Irrelevant on **32 fixed-hash queries per locale**, in both FP32 and int8. In a separate stress slice selected for earlier int8 head changes, Spanish-fit gained **one** known Exact on 12 Japanese queries only under FP32; the paired interval touches zero. Evicting an unjudged item at retrieval rank 500 let an Exact already at rank 8 enter the FP32 head. That isolated result is not evidence of transfer. | [Cohort selection and repro](experiments/quantized_weight_edit/README.md#matched-precision-replay-on-two-locales) · [Separately reported slices](experiments/quantized_weight_edit/esci-multilingual-fp32-replay.json) · [Head-change attribution](experiments/quantized_weight_edit/esci-multilingual-fp32-attribution.json) |
| **Physical multilingual title reindex** | Rebuilt all **14,817** Spanish titles with the locked one-scale edit. The fitted target moved from **547** to **490** (query only), **476** (title only), or **438** (both); all three reached final rank **3** with identical known head grades. Both towers changed **191/192** test candidate sets and **1,103** slots. Matched Exact recall@500 rose **+0.146 points** (paired interval **+0.022 to +0.292**) on this reused test; judged nDCG@500 was inconclusive and the full FP32 head replay tied on known Exact and Irrelevant. | [Tower comparison and fixed-margin breakdown](experiments/quantized_weight_edit/README.md#rebuild-the-title-tower-for-the-locked-spanish-scalar) · [Locked four-arm results](experiments/quantized_weight_edit/esci-multilingual-scalar-reindex.json) |
| **Fresh Spanish queries, same frozen index** | A disjoint 384-query window yielded **59** queries with at least two in-index judgments and one known Exact. All four physical arms tied on Exact and Substitute recall and known Irrelevant. Both towers still changed **57/59** top-500 sets and **345** slots. The original small Exact gain did not replicate on the coverage-eligible slice. | [Coverage and reproduction](experiments/quantized_weight_edit/README.md#fresh-spanish-queries-on-the-same-index) · [Fresh results](experiments/quantized_weight_edit/esci-multilingual-scalar-fresh.json) |
| **Fresh Spanish queries, expanded judgment coverage** | Appended **4,862** fresh titles identically across arms. All **192** disjoint queries now had their **5,253** published judgments in-index. Both towers changed **all 192** candidate sets (1,160 slots), with Exact recall **+0.062 points** (paired interval **−0.095 to +0.269**), Substitute recall slightly lower, and no clear judged nDCG@500 gain. The added coverage did not establish a transferable win. | [Protocol and commands](experiments/quantized_weight_edit/README.md#fresh-spanish-queries-with-an-expanded-catalog) · [Full four-arm results](experiments/quantized_weight_edit/esci-multilingual-scalar-fresh-union.json) |
| **Which fresh candidates actually changed?** | With both towers, **1,154 of 1,160 arrivals were unjudged**; two known Exact entered and two exited. A one-swap cap cut replacements **1,160 → 192** but still changed every list, with an inconclusive Exact effect. One-swap versions of query-only and title-only each evicted one Exact without admitting any. | [Cap and grade-flow audit](experiments/quantized_weight_edit/README.md#grade-flow-and-fixed-caps-on-the-fresh-catalog) · [Full paired results](experiments/quantized_weight_edit/esci-multilingual-scalar-fresh-union-audit.json) |
| **Single-weight Spanish final heads, matched FP32** | All four arms tied at **779 known Exact / 68 Irrelevant** over 192 original queries and **144 / 14** on the fixed 32-query fresh sample. On the original cohort, both towers admitted **two known Substitutes into one head** (each isolated tower admitted one); none of that grade change appeared on the fresh sample. Judge local repairs separately from average improvement. | [Three replay commands and grade attribution](experiments/quantized_weight_edit/README.md#matched-fp32-heads-for-the-spanish-scalar) · [Original 192 heads](experiments/quantized_weight_edit/esci-multilingual-scalar-reindex-heads.json) · [Fixed 32 fresh heads](experiments/quantized_weight_edit/esci-multilingual-scalar-fresh-union-heads.json) · [Grade flow](experiments/quantized_weight_edit/esci-multilingual-scalar-head-grade-flow.json) |
| **Physical title reindex** | Re-encoded all **47,084** titles with the 13-scale edit. The cached-vector approximation recovered identical top-500 **membership on all 256 queries**, but only **245** ordered lists; 23 title rows differed in at least one int8 bin. The full physical rebuild confirmed the query-only Exact gain of **+0.165** points turned into **−0.079** when both towers were edited. | [Reconstruction and physical results](experiments/activation_ablation/minilm-sparse-physical-reindex-confirmation.json) · [Method and reproduction](experiments/activation_ablation/README.md#resumable-final-replay-and-full-physical-reindex) |

### Current questions and next tests

1. **Can we protect relevant incumbents directly?** The first fit-only margin constraint trial did not transfer. Widen the repair-pair pool and compare exact versus soft constraints at the same sparsity budget. [PCGrad](https://arxiv.org/abs/2001.06782) motivates treating conflicting objectives separately; the completed experiment used explicit margin constraints, not PCGrad.
2. **What changes when both towers are edited?** English MiniLM retrieval changed sign when both towers were physically rebuilt; on Spanish E5 the title tower strengthened the one fitted repair but changed almost every held-out list. Verify end-to-end held-out grade impact before treating either candidate result as a win.
3. **Can we train against the actual cutoff rather than a judged proxy?** The controlled static vs refreshed comparison did not improve held-out Exact, and positives often had to pass many unlabeled competitors, not just one judged negative. A single actual-cutoff competitor also failed to add held-out Exact. A [soft-rank objective](https://openaccess.thecvf.com/content/CVPR2022/papers/Patel_Recallk_Surrogate_Loss_With_Large_Batches_and_Similarity_Mixup_CVPR_2022_paper.pdf) over nearby competitors also failed to transfer and increased churn. Widening the Exact target bank from 134 to 575 yielded a small original-only point estimate with no fresh gain. The third frozen-window test did not confirm the gain. Full reranking found an isolated original win for the half bank from evicting a harmful item, but neither admissions nor evictions produced enough measured fit signal to improve candidate Exact in the first weighted pilot. The matched head replay also found no net improvement from either weighting. WANDS BGE and E5 also yielded no reliable Exact gain; the BGE tail cap reduced collateral at nearly unchanged point estimates. The full matched replay and a second frozen cross-encoder agreed on no grade gains, though they changed different heads. The attribute routing pilot reduced churn, not head errors. Next, learn an edit within a specific scope rather than routing a global patch, and check on a new cohort. On [Spanish and Japanese ESCI](https://arxiv.org/abs/2206.06588), [multilingual E5](https://arxiv.org/abs/2402.05672) selected different edits that did not improve Exact across locales. The first shared fit failed both-locale validation guards. Compare the two single-locale patches under the same frozen multilingual cross-encoder, then test whether scope-specific matched admissions can protect actual meaningful downstream cases.

When adding a result, record the model, data and cutoff, what determined the weights or policy, the control, the held-out change and uncertainty, and any collateral moves. Link to the executable code and artifact. The standard 256/96 cohorts are held out within each fit but reused across research rounds; a development win on either needs confirmation on a third, untouched cohort. Mark validation, exploratory findings, failures, and pending tests explicitly; do not promote a method just because one selected case improved.

## Original BEIR baseline

Missed-pair training alone did **not** improve full-corpus retrieval reliably. On NFCorpus it lowered normalized top-500 set gain by 8.69 percentage points for BGE and 15.58 points for E5, versus their frozen baselines. Ordinary pairwise training improved BGE by 2.89 points. On SciFact, the missed-pair deltas versus frozen baselines were small and uncertain, and there were far fewer usable train pairs.

The same missed-pair adapters were more useful as conservative selectors: restricting them to at most 25 evictions at original ranks 251–500 increased NFCorpus set gain by 0.95 points for BGE and 0.53 for E5 without changing the original first-stage head. That is a small held-out result on these datasets, not a production effect. The practical follow-up is to compare mixed global-plus-boundary training and a stronger frozen downstream ranker before changing first-stage retrieval.

### Follow-up: mix ordinary and missed pairs

The [mixture sweep](results/mixed/RESULTS.md) tests 0%, 10%, 25%, 50%, and 100% explicitly missed pairs at the same training-pair budget, with three seeds. It reruns both full-corpus retrieval and the fixed-pool 25-swap policy and compares mixtures against each policy's own ordinary-pair control.

### Follow-up: direct checkpoint edits

Inspired by [Weight Coding](https://arxiv.org/abs/2611.29613), the [checkpoint edit experiment](results/weight_edit/RESULTS.md) searches final normalization gains and biases in the public BGE and E5 query encoders. It keeps the document index and scoring procedure fixed, performs no backpropagation, and replays all held-out queries through the physically edited ONNX checkpoints. The selected bias edit improved NFCorpus SetGain@500 by 1.32 pp for BGE and 1.63 pp for E5, while first-stage nDCG@10 declined and the fixed MiniLM downstream probe had no clear gain.

## What runs

- **First stage:** Okapi BM25, BGE-small-en-v1.5, E5-small-v2, and all-MiniLM-L6-v2. Dense scoring uses exact cosine over the corpus; the three encoders run on CPU with pinned ONNX model versions.
- **Public data:** BEIR **NFCorpus** (graded judgments) and **SciFact** (binary judgments). Each dataset uses its own training labels and held-out test labels. NFCorpus adds its graded development judgments to the binary training judgments because the official training split has no grades above one. Development queries supersede same-text training queries, and any overlap with held-out test IDs or case/whitespace-normalized text is removed. Training is capped at 1,200 queries, retaining eligible graded queries before deterministic sampling of the remainder. Evaluation uses every test query with a positive judgment.
- **Interventions:** On a fixed BM25 or BGE pool, compare the original ranks with three learned linear pairwise scorers using identical score/rank features from BM25, BGE, and E5. Report ordinary unrestricted pairwise training, cross-boundary pairwise with unit weights, and cross-boundary pairwise with graded utility weights. MiniLM is excluded from those features and is used as a frozen downstream ranking probe.
- **Deployment policies:** Pair the best-scoring outside item with the weakest inside item and swap only when the outside score is strictly greater. Preserve the original top 10, restrict incoming candidates to original ranks 501–2,000, and cap swaps at 10, 25, or 50 (25 is the main comparison). A separate tail-only policy uses the same graded model but can evict only ranks 251–500. Compare also with full reranking of the same pool and a non-deployable label oracle.
- **Measures:** Recall@500 and normalized SetGain@500 measure membership. First-stage nDCG@10 and @500 measure order; downstream nDCG@10 measures the top 500 after rescoring it with the same frozen MiniLM similarity function. Also report judged coverage, top-2,000 recall, and promotion/eviction counts.

## The full retrieval test

Separately start from frozen BGE and frozen E5 and retrieve 2,000 per training query before any learning. Mine cross-cutoff pairs: a judged better item at rank 501–2,000 and a lower-grade incumbent at 251–500. This focuses the adapter on challengers competing with the lower-ranked half of the original candidate set. Mine only training queries. Train a query-side linear residual **q' = q + (qP)W**, where P is a rank-24 uncentered SVD basis fitted from training-query embeddings and W starts at zero. The base encoder and document embeddings stay frozen; W learns to improve the query/document dot-product margins on the mined pairs, using ten passes of Adam with a fixed margin multiplier of 10. Document vectors can be reused unchanged. Raw dot products and cosine induce the same ranking over normalized documents for a fixed query.

Compare global pair mining and boundary mining at identical pair counts, using the same optimizer and budget. Boundary-uniform and boundary-gain use the exact same pairs in the same order. Evaluate each trained adapter on untouched test queries by scoring the **full corpus again**, not by rescoring just the original 2,000. Also test a separate tail-only 25-swap policy on the original candidate pool as a bridge between the two experiments.

## Training objective

For a query with a higher-grade candidate p and lower-grade candidate n, define score difference s(p) − s(n). Minimize the weighted logistic pairwise loss, **w × softplus(s(n) − s(p))**, with L2 regularization. The boundary-aware arms draw p from ranks 501–2,000 and n from ranks 11–500 in the base retriever's output. In the graded arm, w = gain(p) − gain(n), where gain(y) = 2^y − 1. Per positive, up to twelve lower-grade items are sampled; train only on base retrieval outputs and training judgments. The same regularization, optimizer and features are used in all three arms.

SetGain@500 is the sum of graded gains in the selected set, divided by the sum of the 500 highest gains available in the query's judgments. A swap within the set cannot change it. Recall uses all judged-relevant documents as its denominator, including those outside the top 2,000.

## Reproduce

Requires Python 3.10+ (reference run uses 3.12), curl, and internet access for the public model and dataset downloads. A CPU is sufficient. The first run downloads and embeds both corpora; subsequent runs reuse cached embeddings. The pinned public checkpoints and the 128-token truncation are part of this benchmark, not a claim to reproduce each model's published scores.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python benchmark.py --cache cache --threads 6
gzip -n -f results/per_query.csv
python report.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python retriever_adapter.py --cache cache --threads 6
python adapter_report.py
python verify_results.py
```

The evaluator also supports `--datasets fiqa` for a larger optional BEIR corpus; that corpus is not needed to reproduce the default run. Set `--out` to keep additional experiments apart from the reference results.

## What this can and cannot establish

- The **fixed-pool selector** cannot recover a document from outside the old top 2,000. The **trained query adapter** can, because it re-retrieves against the full corpus. Neither updates the encoder or benchmarks a production ANN index.
- BEIR judgments are sparse. Unjudged is treated as zero for these conventional offline metrics and as a negative proxy during training; it is not proof of irrelevance. The benchmark reports how many promoted items lack a judgment.
- The graded weights collapse to uniform on binary SciFact. The graded-vs-uniform comparison is informative on NFCorpus, not SciFact.
- The fixed MiniLM downstream probe is an embedding scorer, not a strong cross-encoder or a replica of production ranking. Frozen public models' pretraining exposure is not established, so “held out” refers to the learned pairwise selector's label split.
- Results are observational at the query level: no claim about clicks or production outcomes. Two small domains are not enough to establish a general improvement.

## Sources and reuse

[BEIR paper](https://arxiv.org/abs/2104.08663) and [archived datasets](https://github.com/beir-cellar/beir/wiki/Datasets-available) · [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) · [SciFact](https://github.com/allenai/scifact) · model cards for [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5), [E5](https://huggingface.co/intfloat/e5-small-v2), [E5 ONNX export](https://huggingface.co/Xenova/e5-small-v2), and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

The repo contains original benchmark code and derived evaluation metrics, not copies of corpora, judgments, or model weights. Upstream sources retain their own licenses and terms.

### Related work

[LambdaLoss](https://research.google/pubs/the-lambdaloss-framework-for-ranking-metric-optimization/) motivates metric-weighted pairwise ranking losses, and [STAR/ADORE](https://arxiv.org/abs/2104.08051) studies hard negatives for dense retrieval. This is a controlled test of cutoff-focused sampling and swaps with frozen retrievers, not an implementation of either method or a novelty claim.

### Direct weight lab

See the [experiment log](results/weight_lab/PROGRESS.md) and
[results](results/weight_lab/RESULTS.md). These sweeps edit the existing query
encoder weights and keep the underlying document vectors unchanged.

```bash
pip install -r requirements-weight-edit.txt
OPENBLAS_NUM_THREADS=2 python weight_lab.py --cache cache
OPENBLAS_NUM_THREADS=2 python weight_lab.py --cache cache --projection --out results/weight_lab/projection
OPENBLAS_NUM_THREADS=2 python weight_lab.py --cache cache --distill --out results/weight_lab/distill
OPENBLAS_NUM_THREADS=2 python weight_lab.py --cache cache --transfer --out results/weight_lab/projection
python weight_lab_report.py
```

To recreate one checkpoint from its published recipe without rerunning the sweep:

```bash
python weight_lab.py --cache cache --out results/weight_lab/projection \
  --model bge --selection set --materialize /tmp/bge-edited.onnx
```

### Ranker-aware follow-up

See the [follow-up report](results/ranker_followup/PROGRESS.md).
The oracle uses held-out relevance labels by design and is not deployable.
Both learner arms select direct E5 edits on fit/validation only.

```bash
pip install -r requirements-weight-edit.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python ranker_oracle.py --cache cache
python ranker_signal.py --cache cache
python ranker_protect.py --cache cache
python ranker_blend.py --cache cache
python ranker_fusion_audit.py --cache cache  # requires the direct weight lab ONNX outputs
```

The visibility diagnostic compares the earlier bias and distillation
checkpoints after those experiments have regenerated their local ONNX
files: `python ranker_diagnose.py --cache cache`. The optional
`python prepare_fiqa_cache.py --cache cache` command prepares the same
full FiQA document indexes in resumable chunks.

### Ranker expansion

See the [expanded benchmark log](results/ranker_expansion/PROGRESS.md).
These commands add an untouched ArguAna test and compare fixed, learned, and
cross-encoder reranking while keeping the candidate set at 500.

```bash
pip install -r requirements-weight-edit.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python prepare_fiqa_cache.py --dataset arguana --chunk 1024 --cache cache
python ranker_expansion.py --cache cache --datasets arguana
python ranker_adaptive.py --cache cache --fresh arguana
python ranker_expansion.py --cache cache --datasets scifact nfcorpus arguana --models e5 --cross
python ranker_expansion_report.py
```

### Semantic relevance for product search

See the [public ESCI pilot](results/semantic_relevance/PROGRESS.md).
This tests graded product-intent matching rather than generic document
retrieval. The original title/list data is downloaded as needed and not
included in this repository.

```bash
pip install -r requirements-semantic-relevance.txt
OPENBLAS_NUM_THREADS=2 python semantic_relevance.py --cache cache
OPENBLAS_NUM_THREADS=2 python semantic_gate_probe.py --cache cache
OPENBLAS_NUM_THREADS=2 python semantic_transfer.py --cache cache
```

### Joint query–product verifier

See the [semantic verifier report](results/semantic_verifier/PROGRESS.md).
This reuses the public ESCI data and trains only the existing quantized
classifier of the pinned MiniLM cross-encoder. The same held-out queries,
product candidates and class retention floors apply to each arm.
The document and cross-encoder caches can be resumed.

```bash
pip install -r requirements-semantic-relevance.txt
OPENBLAS_NUM_THREADS=2 python semantic_verifier.py --cache cache
```

### Targeted attribute conflict checks

[Lab notes and aggregate results](results/attribute_conflicts/PROGRESS.md) compare typed measurement/model conflicts and an accessory-relation rule on frozen E5 and MiniLM, with validation-only calibration and separate exact/substitute retention. The results include negative outcomes and false-block counts. Reproduce with `python attribute_conflicts.py --cache cache` using the verifier dependencies.

### Admission fusion and natural retail transfer

[Gate-only fusion](results/gate_fusion/PROGRESS.md) holds rank ordering fixed and requires separate exact and substitute retention without worsening validation irrelevant admission. [Wayfair WANDS](results/wands_transfer/PROGRESS.md) tests structured attributes as narrow vetoes, positive ranking evidence, and bounded candidate swaps over a full 42,994-product catalog. Wayfair Partial is reported separately and is not treated as Amazon ESCI Complement.

### Activation tracing and causal ablations

[Dedicated experimental track](experiments/activation_ablation/README.md): trace query–item pairs, swap a single contextual token, mask physical classifier/projection weights, bypass full blocks or attention/FFN sublayers, and measure full-catalog E5 candidate changes. Code, controls and aggregate results live together under that directory on `main`.

### Local model edits

[Single-result edit experiments](experiments/single_result_edit/README.md) ([weight-selection guide](experiments/single_result_edit/SELECTION.md)) test whether one physical E5 weight can correct one known missed Exact candidate, and separately audit how many other scores, top-ten orders, and top-500 sets move.

### Quantization-aware direct retail weight edits

[Quantization-aware training on public retail judgments](experiments/quantized_weight_edit/README.md) compares matching float-trained and rounding-aware physical LayerNorm edits with the same frozen index and judged boundary shortlists. The WANDS tests do not support promoting a shared edit; the sparse one-result cases above answer a different question.
