# How the small edits were selected

The goal was to find **an existing weight that can change a particular ranking decision**, not to assign a semantic meaning to that weight. The pinned ONNX graph and the frozen item index make it possible to predict the effect of an edit, then test it by writing the weight and running the encoder again. A successful weight is a working intervention under the stated scorer and guard set. It is not necessarily unique or “the weight responsible” for the error.

[Selected coordinates and exact stored deltas](selection-records.json) (rebuild with `python experiments/single_result_edit/selection_records.py`) · [Results](STATUS.md) · [Activation-based mask selection](../activation_ablation/README.md#how-the-ablation-targets-were-picked)

## Results in brief

- **Pick the error first, then the weights.** For a known mistake, freeze the baseline list, measure the gap to the real cutoff, and use that margin to rank signed perturbations. For a low-count support, rerun the combined edits rather than assuming scores add. Write the chosen values into the checkpoint and test the actual graph with the same batching before and after.
- **Many coordinates can fix an isolated error.** In one WANDS demotion, 243 of 768 signed one-step changes passed the initial margin screen. None passed all three fitted phrasings together. Exhausting both signs and every coordinate through amplitude 24 found one shared passing edit at that smallest magnitude; it fixed two of five held-out wording failures, versus three for the larger +47 edit. [Original screen](wands-reranker-coordinate-control-down.json) · [joint minimum](wands-reranker-robust-coordinate-gated-2.json) · [held-out replays](wands-reranker-robust-coordinate-heldout-2.json).
- **Protecting one ranking is not the same as protecting the model.** Title-token exposure and matched batches can make a hit local to one list, yet other queries may retrieve titles with that token. In WANDS only eight of 74 enriched cases had both a unique row on the target list and a cutoff gap of at most 0.30 logits. Exact pair routing offers stricter protection at serving time; it is a separate mechanism. [Opportunity count](wands-reranker-opportunity.json) · [same byte, three serving policies](wands-reranker-promotion-scoped-dose-7.json).
- **First-stage recall and final relevance are different outcomes.** All seven tested near-cutoff ESCI edits retrieved the judged Exact, but none put that item in the frozen reranker's top ten. Test with the downstream ranker and measure set membership, order, scores and known labels separately. [Downstream replay](esci-near-token-rerank-census.json).

## First fix the error and the split

- **Target-first retrieval tests:** Before proposing a weight, rank all products with the unchanged model and choose a publicly judged Exact that missed the top 500. The original E5 tests used rank bands 501–520, 555–590, and 700–850; within each band the closest qualifying baseline miss wins, with a stable query/item tie-break. The float and FFN runs used 32 deterministic design guards and separately audited 352 WANDS queries that did not select the weight. The first quantized case searches qualifying near misses in 501–520.
- **Retrospective event mining:** The stacked edits and the BGE channel-25 example reverse the question: among score changes we can isolate, which already-known judgments would improve? I used target judgments and *other* benchmark query codes during this selection. Those other queries are guards, not unseen evidence. Separate untouched ESCI query strings test transfer after the weight is fixed.
- **Demotion and reranking:** For demotion, choose a judged Irrelevant inside a predeclared rank band before looking for a weight, then require it to fall below the tested cutoff. For the MiniLM reranker, pick the smallest same-query acceptable-vs-Complement inversion between 0.03 and 0.8 logits in the fit split. That is a pairwise score-reversal test, not a first-stage admission test.
- **Outcome levels are separate:** A usable target can be admitted while another Exact is displaced. Unchanged top-500 membership is less strict than unchanged order, which is less strict than unchanged scores. Independent queries are never used for the selection of the specific patch being reported.

## What each search actually optimized

| Edit family | How the weight or support was picked | Evidence and reproduction |
|---|---|---|
| **One final LayerNorm bias, float32** | Sweep each of the 384 coordinates in both signs. Solve where the target item's score crosses each competitor under that one coordinate; test the first buffered crossing that admits it. Cap the perturbation, then rank feasible candidates either by smallest proposed change or by fewest guard-list swaps, then fewer top-ten order changes, then smaller magnitude. | [Search](run.py), [results](results.json), [why some signed directions cannot preserve membership](membership-certificate.json). |
| **One final LayerNorm scale, float32** | Same crossing search, but an edit to scale has a different effect for each query: multiply the change by that query's pooled normalized feature. Compare absolute parameter change and guard churn, not activation magnitude alone. The legacy `beta_index` JSON key is also the coordinate field in the scale run; `physical_mutable_initializer` identifies the actual tensor. | [Search](run.py), [scale results](gamma.json). |
| **One last-FFN projection weight** | Capture each token's FFN activation and pre-LayerNorm residual. Differentiate the target-vs-cutoff score gap with respect to each FFN input-unit/output-channel pair. Shortlist the best estimated small-change candidates and the best candidates penalized for high guard activation. Replay nonlinear LayerNorm on the shortlist, find a real rank crossing, and choose by guard churn. This is not an exhaustive scan of all 589,824 matrix entries. | [Search](ffn_weight.py), [physical result and activations](ffn.json). |
| **Small guarded bias set / rank-one FFN edit** | Bias solver pre-ranks coordinates by target-vs-tail document contrast divided by a guard-cutoff sensitivity term. On that support minimize total absolute movement while enforcing target admission and guard comparisons via a cutting-plane LP. Physical stored-float replay is the final check. The separate rank-one control restricts to active target FFN units, subtracts their projection into the guarded token-state span, then chooses the output column by target margin sensitivity. Rank one is **not** one parameter. | [Sparse bias solver](protected.py), [15-float result](protected-strict-near.json), [22-float result](protected-large-96.json), [FFN null-space control](rank_one_null.py). |
| **One final bias under row rounding** | For every eligible coordinate and sign, compute how far the target and every guard are from the next rounding boundary. Reject changes which could move a guard's code or alter its row scale. Within the remaining interval, test target code steps in the full-catalog scorer and pick the smallest feasible edit for the chosen target. The edit changes a real float in ONNX; only the emitted embedding codes are rounded. | [Search](quantized_plateau.py), [E5 int8 trace](plateau-window.json), [model/precision crossover](model_crossover.py). |
| **One scale, or scale + bias on the same channel, under row rounding** | Reconstruct the activation multiplier for each query and express its displacement as `activation × Δscale + Δbias`. With scale alone, intersect the allowed intervals and choose the widest feasible interval's midpoint. With both weights, solve two-variable linear constraints keeping guard codes in their bins while moving the target code, and prefer the largest slack before a protected bin crosses. Reject on physical replay if any required guard changed or the item was not admitted. | [One-scale interval search](gamma_plateau.py), [two-weight LP](affine_plateau.py), [wider BGE guard](bge_affine_guard.py). |
| **Mined single edits and stacked edits** | Enumerate the first isolated bin crossing for each signed direction. Score the target's candidate swaps and count judged Exact/Irrelevant changes. The original stack accepts a net Exact gain **or** net Irrelevant removal and takes candidates in scan order at distinct query and weight coordinates; that can admit an Irrelevant in the same swap. The stricter search disallows Exact loss and net Irrelevant increase. Its widest-guard replay prefers more net Exact gains, more net Irrelevant removals, then the smaller edit. Physically replay both each individual edit and the final stack where applicable. | [Event census](quantized_event_map.py), [stack](plateau_composition.py), [stricter stack](guarded_composition.py), [wide-guard priority](guard_scaling_events.py). |
| **MiniLM classifier bytes / pooler weights** | Measure the effective quantized activation difference of the misordered pair. For each classifier byte, compute the maximum gain it can supply within the stored integer bounds. Rank by gain, then take the smallest prefix that could clear the buffered gap. The nonlinear pooler search screens allowable integer edits by the changed tanh/readout gap and physically replays the best simulated proposal. The multi-batch integer solve instead fits constraints across design batches, then physically replays fresh batches. | [Head search](cross_encoder_weight.py), [sparse bound and replay](cross_sparse.py), [pooler search](cross_pooler_scan.py), [batch-robust search](robust_batches.py). |
| **MiniLM document-token embedding bytes** | Choose words read by the failed item but not its query; minimize same-list readers, then optionally catalog title readers. Begin with signed coordinate probes; the better selector scores each proposal alone against the original full-list cutoff. Materialize the shortlisted bytes and compare against an identically routed baseline. For a selected coordinate, enumerate stored values if the response is not monotone. | [Selection and tests](#can-a-few-minilm-weights-repair-the-downstream-miss), [one-byte sweep](esci-reranker-near-demote-dose-1.json), [serving exposure](esci-reranker-document-replica-exposure.json). |
| **Item offset or exact pair override** | For item offsets, solve the score difference to the target cutoff and compare it with the nearest safety boundary for that product on other query lists. For a pair override, explicitly key the nominated query–item score; inject the item if ANN never retrieved it. These are serving controls, **not** learned model-parameter edits. | [Item promotion](item_bias_census.py), [demotion](item_demotion_census.py), [ANN pair override](ann_pair_override.py). |

The two-channel and shared-weight/two-target controls were deliberately narrower than their parent searches: they test independently guarded bin steps or limited event windows and do not establish what every coordinated multi-weight edit can do. [Two coordinates](quantized_pairs.py) · [two affine channels](paired_affine_plateau.py) · [one bias for two targets](two_queries_one_weight.py).

## Worked example: why BGE bias coordinate 25

1. At a frozen 6-bit row-wise scorer, I scanned both signs of the 384 final-bias coordinates. The other 479 WANDS queries and 4,096 disjoint ESCI train strings were guards. Of 63 isolated WANDS crossings in that cohort, six had favorable known judgment changes without a known Exact loss or net Irrelevant increase.
2. The coordinate-25 proposal ranked first for replay because it admitted **two** judged Exact items. Its target's pooled activation was **0.67123580** and its row scale was **0.08950866**. The boundary between code 7 and 8 is about **0.67131495**. The stored bias change **+0.00007945299** crossed that boundary without moving a guarded code. It was the ranking effect of this boundary crossing, not the size of the activation, that made this coordinate a candidate.
3. Physical replay moved the Exact items **510 → 500** and **511 → 497**; two unjudged items also entered and four unjudged items left. All 4,575 guards stayed unchanged; a reserved 1,500-query probe also stayed unchanged. The broader independent audit, which includes that probe, changed **3/8,952** candidate lists. This was a mined opportunity, not an arbitrary error successfully repaired on demand. [Exact rank and bin readout](mined-patch-detail.json) · [full retail audit](bge-full-retail.json).

For contrast, in the **preselected E5 rank-504 error**, the guard-selected float32 bias was coordinate **312**, while the guard-selected scale was **271**. The FFN search found **unit 804 → output channel 312**, where mean absolute activation was **0.1085** on the target versus **0.0453** on the guards; it was still picked by predicted guard swaps after nonlinear replay, not by taking the most active neuron. Those edits all repaired the target, but did not preserve other-query scores. The E5 int8 and the separate one-scale **501 → 500** case both chose coordinate **12** in **different tensors**. The shared coordinate number is not a claim of shared semantics.

## What to log for each new small edit

Record the checkpoint and scorer precision; whether the failure was preselected or mined; the exact mutable tensor, zero-based coordinates and stored deltas; the candidate family and bounds; the proposal count and selection/tie-break criterion; which queries were allowed to pick the edit; and what physical replay did to the target and untouched audit sets. If there is no passing candidate, report the searched family and budget. Do not convert an exploratory search or a toy activation effect into a claim about how the model represents relevance in general.

**Related 16/64-weight training control.** The [sparse retail training run](../quantized_weight_edit/README.md#how-the-sparse-support-was-selected) does not choose a target-specific intervention. It ranks the full fit-only update by `|Δbias|` or `|Δscale| × RMS(fit activation)`, retrains only those proposed 16 or 64 coordinates, and selects a policy on validation. Its exact stored deltas are indexed separately so a 64-coordinate training support is not mistaken for 64 independent one-weight repairs.

## Does the selector itself matter?

I held the FFN proposal budget at **16** and reran five candidate selectors on the same two preselected misses. Every selector used the same nonlinear solver, the same guard-swap sort, and a real ONNX replay for its chosen candidate. The random control drew from coordinates whose local estimated step fit the cap; it did not sample arbitrary inactive weights.

| Proposal rule | Rank-504 target after physical edit | Other test lists changed | Rank-555 target after physical edit | Other test lists changed |
|---|---:|---:|---:|---:|
| Target margin sensitivity only | 500 | 99 / 352 | 500 | 352 / 352 |
| Margin sensitivity with guard activation penalty | 500 | 53 / 352 | No nonlinear candidate | — |
| Activation contrast × target/cutoff document contrast, without LayerNorm derivative | 500 | 53 / 352 | No nonlinear candidate | — |
| Output-channel contrast only, stable input-order ties | 500 | 118 / 352 | No nonlinear candidate | — |
| Random among locally plausible coordinates | 501 | 91 / 352 | 500 | 351 / 352 |

On the near miss, the guard-aware and activation-contrast rules independently chose the same physical **804 → 312** edit. On the deeper miss, the guard-favoring shortlist found no repair, and the two working controls changed almost every held-out list. This is a small selector comparison, not proof one method dominates; it shows why we separate finding a powerful weight from finding a selective one. [Equal-budget results](ffn-selector-control.json) · [Reproduce](ffn_selector_control.py).

**Refinement: differentiate the actual guard cutoff.** The original guard-aware proposal rule used average activation as a proxy for disturbance. The direct alternative estimates the effect of each candidate weight on each guard's **rank-500 minus rank-501** score gap, ranks by predicted crossings then margin pressure, and uses the same nonlinear replay for the shortlist. At the same budget of 16, it picked **unit 1331 → channel 312** for rank 504 and changed **38/352** held-out sets instead of 53, while still admitting the target. For rank 555, it repaired the target but changed **352/352** held-out sets. The local derivative is a better proposal signal for this near miss, not a certificate or a fix for the deeper case. [Direct-margin selector and physical results](ffn-margin-guard-control.json) · [Selection code](ffn_guard_margin.py).

```sh
python experiments/single_result_edit/ffn_selector_control.py --cache cache --rank-margin-guard-only --out experiments/single_result_edit/ffn-margin-guard-control.json
```

[Wider shortlist, same selector](ffn-margin-guard-control-48.json): with 48 instead of 16 proposals, the rank-504 case picked the same weight and still changed 38 held-out lists. The rank-555 case chose a different projection entry, changing 411 guard slots versus 547 at budget 16, but still moved the candidate set on every held-out query. More proposals improved the design criterion without solving transfer.

### A coordinate is not a semantic identity

I rotated both E5 embedding tables by the same three seeded orthogonal matrices. This preserves the exact dot scorer algebraically; the measured float32 score differences were at most `1.8e-6`, and the target stayed at rank 504 before any intervention. The same one-coordinate search on **normalized embedding factors** then chose axis **312** in the original basis and **276, 9, or 381** in the rotated bases. Each symbolic edit admitted the target at 500. Those rotated axes are directions in an equivalent score representation, **not** original ONNX weights. This is another reason to report how a coordinate was picked rather than give it a concept name. [Basis control](basis-dependence.json) · [code](basis_dependence.py).

## A structurally local option: one input token-embedding weight

The final layer is not the only place to look. An input embedding lookup cannot read a token's row on a query that does not tokenize to that ID. I chose a judged miss first, took only its content tokens (excluding prompt/special tokens), and prioritized rows by the fewest occurrences in the other WANDS queries plus 1,024 ESCI train guards. For each shortlisted row I perturbed each of its 384 coordinates by `±0.0125` in a search-only graph to estimate the target-vs-rank-500 margin derivative. I then tried the most promising coordinates under a fixed step cap, checked the actual full-catalog top 500, and chose the lowest guard token exposure followed by the smallest viable parameter change. Finally I wrote one actual float in `embeddings.word_embeddings.weight` and replayed without the search instrumentation.

| Case selected before any proposed weight | Actual row, coordinate | Stored change | Target | Other query raw embedding rows identical |
|---|---:|---:|---:|---|
| Closest Exact miss in 501–520 | 7497, 222 | −0.0040841 | 504 → 500 | 1,500 / 1,503 guards; 1,499 / 1,500 independent retail strings |
| Closest Exact miss in 555–590 | 4024, 172 | +0.0905939 | 555 → 500 | 1,502 / 1,503 guards; 1,500 / 1,500 independent retail strings |
| Lowest guard token exposure, then nearest Exact miss in 501–520 | 16729, 382 | −0.0076520 | 509 → 500 | 1,503 / 1,503 guards; 1,499 / 1,500 independent retail strings |

All audited guard queries without the edited token had identical raw embeddings. The final case prioritized lexical rarity **before** testing whether a weight could repair the target; the held-out retail cohort still had one changed candidate list. These are float32 retrieval results with a **frozen** item index. Other queries that contain the token can move; the edited scalar is not specific to one query's meaning. [Original rank-first tests](token-embedding-edit.json) · [Rarity-first test](token-embedding-rare-target.json) · [Search and physical replays](token_embedding_edit.py).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --target-rule rare --near-only --tokens 2 --out experiments/single_result_edit/token-embedding-rare-target.json
```

**The token filter applies only if the item index stays frozen.** With the rank-555 edit, re-encoding the 87 product titles that read the edited row changed at least one score for every other benchmark query, changed four additional top-500 sets, and moved the target back to **527**. The matched test re-encoded the same titles with the original weights as its control. In the shallower case, even the matched unedited product re-encoding changed the exact cutoff enough that the query-only repair landed at 501 rather than 500. These are reasons to verify the serving index, not just the checkpoint. [Query-only versus reindexed control](token-embedding-reindex.json).

**Full retail exposure, measured by tokenizer.** Over all **8,952** disjoint ESCI-small test strings, the shallow row was read by two queries (one changed its top-500 set), the deeper row was read by two (both changed their sets), and the rarity-first row was read by three (two changed their sets). I re-encoded every query that read the relevant row. The others cannot access that modified weight under the pinned tokenizer and fixed item index. Thus the deeper repair was a much more selective float32 intervention than a shared final projection weight, but not universal zero collateral. [Full token-exposure audit](token-embedding-full-retail.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_embedding_reindex.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/token_embedding_full_retail.py --cache cache
```

**Reformulations behave differently from a quantized bin trick.** In the query-only float32 token edit, the deeper repair improved the rank for the original query and all seven test phrasings that changed its token sequence but retained the edited token. Adding “find” moved its nominated item **514 → 446**; adding a question mark moved it **706 → 625**, still outside the cutoff. These are unjudged wording probes. The shallow **504 → 500** repair landed at **501** in this different query batch, including on the original wording, so that very narrow admission is runtime-sensitive even without reindexing. [Token-edit formulation replay](token-embedding-reformulations.json).

**Alternative selector on the same shortlist.** Instead of minimizing token exposure first, I replayed each viable candidate on its token-sharing design queries and chose by fewest predicted top-500 replacements, then fewest order changes. For the 504 miss this chose a *less rare* row read by 12 guards, but kept membership unchanged on all **1,503** guards and all **1,500** reserved queries while repairing 504 → 500 in the primary replay. All 12 matching guard queries had changed order and two reserved queries had changed embeddings. This is a genuine choice between minimizing score exposure and minimizing candidate membership changes, not two interchangeable definitions of “untouched.” On the deeper miss it still changed one guard set, and zero of the 1,500 reserved sets. [Rank-guard comparison](token-embedding-ranked-guards.json).

**Did the coordinate and sign matter?** At the same token row and same absolute edit size, none of 32 randomly chosen other coordinates admitted either target under either sign. For the deeper case, the selected direction reached 500, reversing it pushed the item to **606**, and the best matched alternative reached **508**. These are instrumented controls; in that instrumented runtime the shallow selected edit again landed at **501**, while the earlier physical baseline reached 500. The coordinate selection is useful locally; the shallow boundary remains fragile. [Equal-perturbation controls](token-embedding-matched-controls.json).

**Trade a little more movement for a real cutoff buffer.** The shallow edit at exactly 500 could move to 501 with a small batching or index change. I set the target to **490 before re-running the search**. It stayed in the same token row but chose coordinate **204** instead of 222, changed one stored float by **+0.00883871**, and reached **490** in both the primary and the small reformulation batches. The other 1,500 token-free guard queries stayed bitwise unchanged; three token-bearing guard embeddings changed. One reserved embedding changed, but no reserved top-500 membership did. This is a replayed buffer on the fixed index, not a guarantee after reindexing. [Buffered choice](token-embedding-buffered.json) · [independent-batch replay](token-embedding-buffered-replay.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --rank-guard --out experiments/single_result_edit/token-embedding-ranked-guards.json
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --near-only --target-cut 490 --out experiments/single_result_edit/token-embedding-buffered.json
PYTHONPATH=. python experiments/single_result_edit/token_embedding_reformulations.py --cache cache --source token-embedding-buffered.json --out experiments/single_result_edit/token-embedding-buffered-replay.json
```

### Same token-row method on a second encoder

For BGE, the rarity-first rule chose a judged Exact initially at **514** before evaluating any edit. One existing word-table scalar at **[27238, 380]** changed by **−0.02786853** and moved it to **500** in the original physical replay. All **1,503** other guard queries kept bitwise-identical embeddings. None of the **8,952** independent ESCI test strings read token row 27238, so none can be affected by that weight in the query path with the index frozen. That is an exact structural explanation for **10,455** unchanged other queries across these nonoverlapping pools, not a claim about queries that do read the row. [BGE physical edit](token-embedding-bge-rare.json) · [Full BGE tokenizer exposure](token-embedding-bge-full-retail.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --model bge --target-rule rare --near-only --tokens 2 --out experiments/single_result_edit/token-embedding-bge-rare.json
PYTHONPATH=. python experiments/single_result_edit/token_embedding_full_retail.py --cache cache --model bge --source token-embedding-bge-rare.json --out experiments/single_result_edit/token-embedding-bge-full-retail.json
```

In a standalone target-query batch the same BGE edit again reached **500**: it admitted one judged Exact, removed no judged Exact, added no judged Irrelevant, and made **three** candidate replacements. It also changed **42,990** other document scores *within that query*. The structural isolation is to the query path, not to one document score within that query. [Target-side audit](token-embedding-bge-detail.json).

**BGE cutoff buffer and shared-index control.** Prespecifying a rank-490 target selected the **same** word-table coordinate **[27238, 380]**, with a larger stored change (**−0.04652114**). It reached **490** in both the primary replay and a standalone target batch, again without changing any of the 1,503 guarded query embeddings or the 1,500 reserved embeddings. The same token exposure audit applies: the magnitude does not change which queries can read the row. In the target query, four candidates were replaced.

The row was present in **14 WANDS title encodings**. When those products were re-encoded with the patched model, rather than holding the index fixed, the target remained at 500 (or 490 with the buffer), but every other benchmark query had a changed score row. Three additional top-500 lists changed in the buffered case. A fixed query-side patch and a shared-model reindex are not equivalent interventions. [Buffered BGE replay](token-embedding-bge-buffered.json) · [standalone target check](token-embedding-bge-buffered-detail.json) · [original reindex control](token-embedding-bge-reindex.json) · [buffered reindex control](token-embedding-bge-buffered-reindex.json).

### Can the vocabulary row be absent on both sides?

A stricter selector uses only rows absent from both the other query tokens **and all indexed title tokens**, before attempting an edit. That would make the frozen-query isolation structurally compatible with reusing the edited model to encode these same titles. Eligibility is not evidence that any coordinate in the row can fix the rank.

| Encoder / catalog | Baseline miss band | Design queries with judged Exact miss | At least one token absent on both sides |
|---|---:|---:|---:|
| [BGE / full WANDS](token-two-sided-eligibility-bge.json) | 501–520 / 521–600 / 601–2,000 | 14 / 23 / 49 | 0 / 0 / 0 |
| [E5 / full WANDS](token-two-sided-eligibility-e5.json) | 501–520 / 521–600 / 601–2,000 | 10 / 20 / 49 | 0 / 0 / 1 |
| [E5 / sampled ESCI](token-two-sided-eligibility-esci.json) | 501–520 / 521–600 / 601–2,000 | 7 / 18 / 78 | 1 / 2 / 5 |

A query may count in more than one band. The near-band WANDS searches both returned no eligible target. The sole E5/WANDS eligible case in the deeper band was rank **1,915**; the finite-difference search on that row found no one-coordinate repair within the tested cap. [WANDS deep control](token-embedding-e5-deep-both-sides.json).

The two-sided guarantee is conditional on the **actual indexed fields and tokenizer settings**. Absence from these title sequences does not imply absence from a production index built from descriptions, tags, or a newer catalog.

**A two-sided repair on sampled ESCI.** The rarity-first selector found one eligible rank-518 Exact miss before testing any weight. A single E5 word-table scalar **[27006, 359]**, changed by **−0.02312853**, promoted it to **500**. The edited token row was absent from all **17,324** sampled title inputs. The other **1,887** design query embeddings and **1,500** reserved retail query embeddings were physically unchanged. This is an example with both lookup routes protected on the tested sample, not a claim that arbitrary missed items permit it. [Physical ESCI edit](token-embedding-esci-both-sides-local.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_two_sided_eligibility.py --cache cache --model e5 --dataset esci --out experiments/single_result_edit/token-two-sided-eligibility-esci.json
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --model e5 --dataset esci --target-rule rare --require-absent-doc-token --near-only --allow-all-fit-targets --tokens 2 --out experiments/single_result_edit/token-embedding-esci-both-sides-local.json
```

**Reindex and external checks for the 518 → 500 case.** The edited token was absent from all **17,324 indexed titles** at the exact tokenizer settings used by the index. I re-encoded 128 sampled titles with both checkpoints and got bitwise-identical document embeddings in all 128. Across **7,676** ESCI test queries outside the fitting and guard pools, only **two** read that token row, and both changed candidate membership. The target query itself made three candidate replacements, with one judged Exact admitted. [Title and fresh-query audit](esci-two-sided-token-audit.json).

Prespecifying a **490** buffer kept the same rare token row, but selected coordinate **232** instead of 359. One stored change of **−0.06367435** moved the same target **518 → 490** while keeping all 1,887 guard and 1,500 reserved-query embeddings unchanged. The standalone replay also reached 490. It made **eight** candidate replacements for the target and changed the same number of external candidate sets (**two**); the title exposure stays zero because the row and tokenizer are the same. [Buffered two-sided edit](token-embedding-esci-both-sides-buffered.json) · [buffered audit](esci-two-sided-token-audit-buffered.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/esci_two_sided_token_audit.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --model e5 --dataset esci --target-rule rare --require-absent-doc-token --near-only --allow-all-fit-targets --tokens 2 --target-cut 490 --out experiments/single_result_edit/token-embedding-esci-both-sides-buffered.json
```

### How often did the same token rule find a repair?

I enumerated the seven eligible ESCI fit queries with a known Exact miss at ranks 501–520, before trying any weight. Here the index stayed fixed and the selector prioritized low query-token exposure **without requiring zero product-title exposure**. All **7/7** reached rank 500 with one physical token-table scalar. Three selected rows had no other design-query readers; the remaining four were read by one to three other design queries. The query-side proof only covers strings that do not read the row. Conditional on that proof, the physical replay can re-encode just the target and the token readers instead of running the entire cohort.

Across 7,676 external retail queries, five of the seven independent patches changed no top-500 sets, while the other two changed **two** and **three** sets. Two patches had no external readers at all. **Every** selected row in this query-only run was read by at least one title (range **1–88**), so none can claim document-side immunity. This is a census of one narrow sampled fit slice, not a random test of all retrieval errors. [Seven preselected errors](token-embedding-esci-near-census.json) · [full token exposure by patch](token-embedding-esci-near-census-exposure.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --model e5 --dataset esci --target-rule rare --near-only --allow-all-fit-targets --targets-per-band 7 --tokens 2 --structural-probe --out experiments/single_result_edit/token-embedding-esci-near-census.json
PYTHONPATH=. python experiments/single_result_edit/token_embedding_full_retail.py --cache cache --dataset esci --source token-embedding-esci-near-census.json --out experiments/single_result_edit/token-embedding-esci-near-census-exposure.json
```

**Deeper, two-sided controls.** The same title-absence and guard-absence rule repaired a preselected **534 → 500** error. None of the 7,676 fresh ESCI queries or 17,324 titles read the selected row **[18525, 131]**. Within the target query, 12 candidates were replaced and one judged Exact was admitted. In a separate, preselected three-case search at ranks 601–2,000, two cases reached 500, from **639** and **667**, while **917** did not. The 639 case used the same token row as the earlier 518 case and is not an independent query-level replication. [Middle-band full audit](esci-two-sided-token-audit-mid.json) · [deep cases](token-embedding-esci-deep-both-sides.json).

The **667 → 500** case did not just pass its design guards: no indexed title or fresh test query read its token row, so the fixed corpus and every other query in those pools are structurally unaffected. It took a relatively large **+0.18515636** change to one float at **[26605, 141]** and made **17** target candidate replacements. The **639 → 500** alternative used the earlier [27006, 359] row/column with a larger edit, made 25 target replacements, and still changed two fresh query lists. [667 audit](esci-two-sided-token-audit-deep-667.json) · [639 audit](esci-two-sided-token-audit-deep.json).

For the preselected **534** case I also asked the coordinate search to minimize replacements **on the target query**, instead of picking the smallest delta once lexical exposure was tied. With 16 proposals per shortlisted token it chose a different coordinate in the same row, admitted the target at **500**, and reduced replacements from **12 to 9**. The row still had the same zero query/title exposure on the audited pools. This did not find a one-candidate-only swap on that shortlist. [Minimum-target-churn selector](token-embedding-esci-mid-min-swaps.json).

**One membership replacement can still reorder many other results.** In standalone replays, five of the seven near-cutoff cases each made one top-500 membership swap, but **77–295** of the surviving candidates changed relative positions. For example, the **505 → 500** edit replaced one candidate on the target query and left all other audited **memberships** unchanged; the single fresh query that read its row still changed top-500 order. These are counts of changed relative positions, not pairwise inversions. A ranking-preserving guarantee must explicitly protect order as well as membership. [Target rank details](esci-near-token-case-detail.json) · [full list-order audit](token-embedding-esci-near-census-exposure.json).

I ranked a wider shortlist by the target’s surviving order after membership churn. On the rank-505 case it still used one membership swap and reduced changed survivor positions from **201 to 168**, but the one external query reading that row now changed membership as well as order. This is another tradeoff, not a universally more local edit. [Order-prioritized selection](token-embedding-esci-order-control.json) · [held-out order audit](esci-token-order-audit.json).

### Does the exact-search repair survive approximate serving?

I then froze a 64-cell IVF index on the **sampled ESCI** item vectors. Both two-sided edits (**518 → 490** and **667 → 500** under exhaustive scoring) produced a newly admitted target only when all 64 cells were searched. At 48 cells, the index kept **99.2%** of the exact top-500 set on average across the 256 test queries, yet the deeper target still did not enter. The shallower target was already in the approximate top 500 at several probe settings before changing any weights. An explicit known query–item injection admitted both items even when their cells were not searched. This simulation explains why a successful exact-ranking intervention can be irrelevant to an approximate first stage. [ESCI IVF comparison](esci-token-ivf.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/esci_near_token_case_detail.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/esci_token_ivf.py --cache cache
```

**Downstream rank can be the real bottleneck.** Under exhaustive first-stage scoring, the two repaired candidates at ranks **490** and **500** reached only **112** and **61** after the frozen MiniLM cross-encoder. Scoring the union of old/new candidates **once** kept common-pair scores identical and left judged nDCG@10 unchanged on both cases. Reranking the two lists independently changed hundreds of common scores because this graph uses dynamic quantization; the second case then showed an apparent top-ten gain that vanished under the fixed-score comparison, while the newly admitted item still ranked 61. This is why the logged success criterion distinguishes exact admission from a downstream relevance improvement. [Frozen reranker replay](esci-token-rerank.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/esci_token_rerank.py --cache cache
```

The same fixed-score reranking control covered **all seven near-cutoff repairs**. None of the admitted Exact items entered the served top ten (reranked ranks **44–498**), and all seven top-ten lists stayed identical. This is evidence that moving an item over the first-stage cutoff is a different objective from improving the final list, even if the item's label is correct. [Seven-case reranker census](esci-near-token-rerank-census.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/esci_near_token_case_detail.py --cache cache --rerank --out experiments/single_result_edit/esci-near-token-rerank-census.json
```

**Screen for downstream opportunity before selecting weights.** On ESCI fit queries, I scored the union of the current 500 candidates and known Exact misses at baseline ranks 501–2,000. For each miss I simulated inserting only that item and displacing the original 500th retrieval candidate, under fixed second-stage scores. None of the **11** inspected misses eligible for two-sided token locality would reach the final top ten. Relaxing the title constraint and screening **27** missed items on 12 query-local cases also found zero. A title BM25 control gave the same counts. These are separate diagnostic pools that can overlap; they are not a claim about all missing items or every reranker. [MiniLM two-sided](esci-downstream-target-screen.json) · [MiniLM query-only](esci-downstream-target-screen-query-only.json) · [BM25 two-sided](esci-downstream-target-screen-bm25-strict.json) · [BM25 query-only](esci-downstream-target-screen-bm25-query.json).

For a served-list objective, the next target selection rule should require potential downstream benefit before attempting a retrieval-weight repair. Otherwise the patch can solve a true candidate-set error without changing what the user sees.

### Can a few MiniLM weights repair the downstream miss?

**Choose the row from the query, then choose coordinates from their effect on the miss.** For the same preselected Exact that the E5 edit moved from 667 to 500, MiniLM ranked it 61 on the fixed 500-item list. Its tokenizer also reads row 26605. I perturbed each of this row's 384 columns in both directions (up to ±8 stored quantization steps) and measured the target logit minus the score of the original #10 item. That cheap contrast nominated 16 signed columns. I tried 64 bounded step sizes in separate two-pair batches and physically applied the four best proposals to the original ONNX. Under matching full-list batches, the best of the four reached **56**, not top ten. Every trial changed all **499** other same-query scores. The two-pair proxy did not even pick the best full-list coordinate first. [One-byte trials](esci-reranker-token-edit.json).

**Choose combinations by a small beam, not by independently taking the largest changes.** I retained the best single tested step per column among the ten best distinct columns. A width-three beam expanded sets of distinct coordinates and re-evaluated their joint margin on the same two pairs. Physical replays at **2, 4, and 8** bytes reached **57, 55, and 57**, respectively; all changed the other 499 scores. The extra bytes were neither sufficient nor monotonically helpful. These are bounded searches in one row, not a claim that every sparse edit fails. [Beam trials and exact byte steps](esci-reranker-token-beam.json).

**Known-pair override as a locality control, not a learned edit.** On the two repaired candidate sets I separately raised only the known Exact pair's score to the next representable float above the original tenth score. Both moved to **10**, replaced one served item, and changed **zero** other scores. Each added one judged Exact; judged nDCG@10 moved **0.762 → 0.804** and **0.260 → 0.326** under fixed union scores. This requires knowing the pair in advance and guarantees neither generalization nor benefit across queries. If a system needs exact pair locality, this control illustrates the difference between an explicitly scoped score patch and shared model weights. [Override replay](esci-token-rerank-head-override.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --beam --physical 0 --out experiments/single_result_edit/esci-reranker-token-beam.json
PYTHONPATH=. python experiments/single_result_edit/esci_token_rerank.py --cache cache --head-override --out experiments/single_result_edit/esci-token-rerank-head-override.json
```

**Token isolation is insufficient when inference couples examples in a batch.** For the same promotion case, I chose a token from the *target product* rather than from the query. I counted actual tokenized inputs on the fixed list and ranked eligible rows first by how few other pairs read them, then by token ID. Row **8300** was read by the target alone. I used the same signed coordinate and exact stored-byte search as above. The best full-list rank was **59**, versus **61** before the change. Every one of four trials still changed **47** other pair scores in the standard 48-pair batches, even though none of those inputs looked up this row. Activation quantization shares a batch scale; counting parameter access alone is not a sufficient locality check in this deployment path. [Document-row replay](esci-reranker-document-token-edit.json).

**Demotion can be easier than promotion.** On that same fixed list I selected the lowest-ranked judged Irrelevant in the standard-batch baseline top ten, before trying weights. It was rank **7**, with only **0.220** logit to erase relative to the original #11. I chose a token from its title with zero other readers on the list, using the same exposure rule as for promotion, then reversed the two-pair contrast to favor #11 over the bad result. All four physically replayed candidates crossed the cutoff, reaching **13–15**. The first screened edit changed stored MiniLM byte **[18037, 104] by −96**. Again, normal batching changed the other **47** scores in the affected batch. [Standard-batch demotion](esci-reranker-document-token-demote.json).

**The same stored byte can make a truly single-score edit on one list.** I replayed the identical physical weights from the 48-pair trials, changing the evaluation to one pair per inference batch. This eliminates the shared quantization scales. The first **[18037, 104] −96** candidate demoted the same known Irrelevant from **6 to 13** against the singleton baseline, left the other **499 logits bit-for-bit equal** and their relative order unchanged, and replaced one position in the top ten. Known Irrelevants dropped **3 → 2**, with **3** judged Exact items before and after. The analogous promotion edit also preserved the other scores under singleton inference, but did not reach top ten. These are within-list measurements. In the sampled 17,324-title catalog, **9** titles read the demotion row and **13** read the promotion row. No queries in either the 864-query design set or the separate 8,700 unique official-test queries directly read either row, but other queries may retrieve a title that does. [Matched demotion](esci-reranker-document-token-demote-matched-singleton.json) · [Matched promotion](esci-reranker-document-token-edit-matched-singleton.json) · [Lexical exposure audit](esci-reranker-document-exposure.json).

```sh
for mode in edit demote; do
    extra=""
    if [ "$mode" = demote ]; then extra=--demote; fi
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row $extra --out "experiments/single_result_edit/esci-reranker-document-token-$mode.json"
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row $extra --batch-size 1 --replay-weights-from "experiments/single_result_edit/esci-reranker-document-token-$mode.json" --out "experiments/single_result_edit/esci-reranker-document-token-$mode-matched-singleton.json"
done
PYTHONPATH=. python experiments/single_result_edit/reranker_document_exposure.py --cache cache
```

**Measure served exposure, not just catalog frequency.** In the unedited E5 exact top-500 replay over the 8,700 external queries, **1,475** had a candidate whose MiniLM pair actually read the demotion row after truncation (**1,760** pairs). For the promotion row those counts were **1,495** queries and **2,571** pairs. Even with zero direct *query* readers, 9 or 13 affected *titles* in a candidate catalog are enough for substantial exposure. These are counts of readers, not counts of score or relevance changes; those external lists were not reranked with the edited checkpoint. [Served exposure](esci-reranker-document-served-exposure.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_document_exposure.py --cache cache --served --out experiments/single_result_edit/esci-reranker-document-served-exposure.json
```

**Isolate only token readers, not all 500 pairs.** I kept the original 48-pair grouping, removed the single row-reading pair from its group, and ran it alone. This changed the call count from **11 to 12**, not 500. With that same routing on both checkpoints, all four matched byte choices moved the result **6 → 11**, with **zero** other scores or relative positions changed. Switching the *baseline* from fully batched to this routing policy did alter **48** scores (including the target), so comparing the edited routed checkpoint directly with the unrouted baseline would overstate the effect of the weight. Ranking eligible document tokens first by same-list reads, then by sampled-catalog title reads, picked the same row in this case (9 reading titles). [Selective batching](esci-reranker-document-token-demote-selective.json) · [Catalog-aware selector](esci-reranker-document-token-demote-catalog-guard.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --isolate-row-readers --replay-weights-from experiments/single_result_edit/esci-reranker-document-token-demote.json --out experiments/single_result_edit/esci-reranker-document-token-demote-selective.json
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --isolate-row-readers --catalog-guard --out experiments/single_result_edit/esci-reranker-document-token-demote-catalog-guard.json
```

**Strict pair scope without changing baseline batching.** The weights can remain in a separate checkpoint. For just the exact known pair, take the difference between its edited and original **singleton** logits and add that difference to its original **batched** logit. Everything else uses the original model and original batch policy. The same first-selected byte supplies a **−0.415** logit correction, moves the item **7 → 13** under the original serving baseline, and changes no other scores. Relative order of the other 499 and the count of judged Exacts stayed unchanged. This tests a conditional deployment mechanism, not a universally local global checkpoint: the exact pair key is required, and no benefit is assumed for paraphrases or other products. [Scoped weight-derived correction](esci-reranker-document-token-demote-scoped.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --scoped-pair --replay-weights-from experiments/single_result_edit/esci-reranker-document-token-demote.json --out experiments/single_result_edit/esci-reranker-document-token-demote-scoped.json
```

**Replication gave a narrower answer.** I reused all seven preselected ESCI near-miss queries but kept their original E5 candidate lists unchanged. On each list, I selected the lowest-ranked judged Irrelevant in the original MiniLM top ten, where one existed. Four lists had none; the other three had an eligible case. Using catalog-aware row selection, selective isolation and two physical one-byte trials per case, **0/3** crossed the cutoff. The selected rows occurred in only **1, 2, and 1** catalog titles, and all six trials left the other 499 scores exact, but locality did not imply sufficient leverage. [Replica 1](esci-reranker-near-demote-1.json) · [replica 4](esci-reranker-near-demote-4.json) · [replica 6](esci-reranker-near-demote-6.json). The four skips are recorded in the same directory: no judged Irrelevant does not establish that the top ten contained no bad results.

```sh
for i in 0 1 2 3 4 5 6; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --physical 2 --near-index "$i" --out "experiments/single_result_edit/esci-reranker-near-demote-$i.json"
done
```

**A bigger two-pair shortlist did not solve the replication misses.** In replicas 1 and 4, I reused the short-context same-row beam at 2, 4 and 8 bytes. None crossed the cutoff in full-list replay. In replica 4 the short-context proxy at four bytes was actually **+0.133**, predicting a successful demotion, yet the result stayed **#9**. Selectivity remained exact. The discrepancy motivates a selector that compares a singleton target against the *frozen full-list* cutoff rather than rescoring the target and comparator together. [Beam replica 1](esci-reranker-near-demote-beam-1.json) · [beam replica 4](esci-reranker-near-demote-beam-4.json).

```sh
for i in 1 4; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --beam --physical 0 --near-index "$i" --out "experiments/single_result_edit/esci-reranker-near-demote-beam-$i.json"
done
```

**Use the deployed cutoff and score each proposal independently.** I held the original routed #11 score fixed, applied test deltas only to the target pair, and ran each proposal alone so neither the comparator nor the other proposals could affect its quantization. Within the same row I screened both signs across 384 byte coordinates (up to 32 steps), then tested bounded step sizes on the top 16 signed coordinates. I kept the best tested step for each of the ten strongest distinct columns and used the same width-three beam to choose combinations. Every reported final choice was written into the original ONNX and replayed on the full 500.

On replica 1, this picked **[18808, 46] +96** and **[18808, 203] +96** together. The proxy and actual margins against #11 matched (**+0.067**); the bad result moved **6 → 14**, the other 499 scores and their relative order stayed exact, and judged Irrelevants in the top ten fell **2 → 1**. The same budget and row had failed with the original two-pair proxy. This is a second fixed-list case, not a general rule for arbitrary target errors. [Aligned replay](esci-reranker-near-demote-aligned-1.json).

```sh
for i in 1 4; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --initial-step 32 --beam --near-index "$i" --out "experiments/single_result_edit/esci-reranker-near-demote-aligned-$i.json"
done
```

Replica 4 remained in the top ten even at eight bytes (**9 → 10** at best); its best tested routed margin was **−0.217**. In replica 1, a follow-up allowed the full uint8 range instead of capping each change at 96, widened the signed shortlist to 32, and used an initial ±64 probe. **One** byte **[18808, 46] +135** was sufficient for **6 → 14**. It lowered the bad result past the cutoff by **0.071**, with all other scores exact. The wider screen exposed the coordinate; it does not establish that crossing the cap was necessary, as the sweep below shows. [Harder replica](esci-reranker-near-demote-aligned-4.json) · [Full-byte search](esci-reranker-near-demote-full-byte-1.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --initial-step 64 --cap 255 --proposals 32 --near-index 1 --out experiments/single_result_edit/esci-reranker-near-demote-full-byte-1.json
```

For replica 4 I checked the next two catalog-ranked title tokens before trying weights. Those rows had **1** and **8** other pair readers on the target list, so the strict method rejected them rather than relaxing the definition of untouched. [First skipped row](esci-reranker-near-demote-aligned-4-row1.json) · [second skipped row](esci-reranker-near-demote-aligned-4-row2.json).

**Find the smallest dose, not just the first good-looking edit.** Once [18808, 46] was selected, I enumerated **all 256 stored values** at that one coordinate. Only **10** passed the margin test; steps **+93** and **+98** passed while **+94 through +97** did not. Thus a smooth or monotone interpolation, including bisection, can miss passing doses. The original byte was 120. The smallest successful absolute step was **+93 → 213** (below the initial cap but absent from the initial step grid); it reached **#11** and changed none of the other 499 scores. This is exhaustive at that coordinate, not across all weights. [Exact dose sweep](esci-reranker-near-demote-dose-1.json).

For the two-byte recipe, I searched a step-8 grid and refined in the neighborhoods of the three cheapest passing combinations. The minimum seen across **841** tested pairs was **[18808, 46] +52** and **[18808, 203] +26**, **78** total steps versus **192** in the original beam recipe. It also reached **#11** with the other 499 scores exact. This is a count-vs-magnitude tradeoff: one stored parameter at +93, or two at total +78, with the same list effect. [Two-byte shrink search](esci-reranker-near-demote-shrink-1.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --initial-step 32 --physical 0 --near-index 1 --dose-from experiments/single_result_edit/esci-reranker-near-demote-full-byte-1.json --out experiments/single_result_edit/esci-reranker-near-demote-dose-1.json
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --initial-step 32 --physical 0 --near-index 1 --shrink-beam-from experiments/single_result_edit/esci-reranker-near-demote-aligned-1.json --out experiments/single_result_edit/esci-reranker-near-demote-shrink-1.json
```

The original instrumented selector allowed 128 input tokens while physical serving replay uses 96. Rerunning the replica-1 one-byte search with **96 in both stages** produced the same four choices, margins and ranks. Keep the token budget in the selector record: it matters when a chosen token is close to truncation. [Matched 96-token screen](esci-reranker-near-demote-serving-limit-1.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --screen-token-limit 96 --initial-step 64 --cap 255 --proposals 32 --near-index 1 --out experiments/single_result_edit/esci-reranker-near-demote-serving-limit-1.json
```

**A unique catalog title is still not a unique pair.** Using the actual 96-token MiniLM limit, successful replica-1 row **18808** appeared in one sampled title and no standalone audit queries. Yet that one title entered the E5 top 500 and read the row in **119 of 8,700** external queries. Replica 4's row appeared in two titles and **544** other query lists. The original promotion and demotion exposure counts stayed the same when changing the audit from 128 to 96 tokens. These are exposures, not measured relevance changes. A single-title row edit still needs explicit pair scope if the guarantee is global. [96-token serving exposure](esci-reranker-document-replica-exposure.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_document_exposure.py --cache cache --served --extra-row replica1=18808 --extra-row replica4=12081 --out experiments/single_result_edit/esci-reranker-document-replica-exposure.json
```

**Check whether the dose behavior is specific to the quantized export.** I reused the same query–item pair, row, column and real embedding steps in the [published float MiniLM graph at the same revision](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a/onnx). Across the 135 adjacent nonnegative step comparisons, the float logit never rose while trying to demote the target. The quantized singleton logit rose **66** times. This comparison implicates differences in the quantized inference path but does not separately identify the role of static weight rounding versus dynamic activation rounding. At the equivalent of +135 quantized steps (a stored float delta of **+0.76754**), physical float replay demoted the item **5 → 12** with **zero** other score changes **without** singleton serving. The +93-equivalent float edit reached only #10. A useful float dose need not match a useful quantized dose. [Float control and both curves](esci-reranker-near-demote-float-1.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --screen-token-limit 96 --physical 0 --near-index 1 --float-from experiments/single_result_edit/esci-reranker-near-demote-dose-1.json --out experiments/single_result_edit/esci-reranker-near-demote-float-1.json
```

**Cross-query collateral is real, not just hypothetical.** I physically ran the **[18808, 46] +93** MiniLM checkpoint on all **119** external query–title pairs that read this row in the exact top-500 replay. All 119 singleton scores changed: **84** fell and **35** rose, with deltas from **−0.281 to +0.554**. These were score replays, not full-list rank evaluations or judged relevance effects. The sign change across query contexts is direct evidence against treating this weight as a universal “demote this product” switch. [Physical exposure audit](esci-reranker-document-replica-physical-exposure.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_document_exposure.py --cache cache --served --extra-row replica1=18808 --extra-row replica4=12081 --audit-patch experiments/single_result_edit/esci-reranker-near-demote-dose-1.json --out experiments/single_result_edit/esci-reranker-document-replica-physical-exposure.json
```

**Try selecting the dose to protect other queries.** I hashed the 119 exposed external queries into **59 fit guards** and **60 untouched audit queries**. Of the ten doses that passed the target’s cutoff test, the selector minimized fit mean absolute score movement; worst fit movement and absolute step broke ties. It picked **+117** instead of the minimum passing **+93**. Both physically demoted the target to #11 with all 499 same-list neighbors unchanged. The larger step reduced fit mean absolute drift **0.0408 → 0.0382** and held-out *maximum* drift **0.179 → 0.162**, but held-out *mean* drift **increased from 0.0325 to 0.0360**. No external scores stayed exact among the exposed pairs. The human-readable result reports physical ONNX measurements rather than assuming the instrumentation matches every off-target score. Fit-guard selection did not generalize on its own objective. [Guard selections and held-out comparisons](esci-reranker-guarded-dose-1.json) · [physical target check](esci-reranker-guarded-dose-target-1.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_document_exposure.py --cache cache --served --extra-row replica1=18808 --extra-row replica4=12081 --audit-patch experiments/single_result_edit/esci-reranker-near-demote-dose-1.json --guard-dose --out experiments/single_result_edit/esci-reranker-guarded-dose-1.json
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --screen-token-limit 96 --physical 1 --near-index 1 --replay-weights-from experiments/single_result_edit/esci-reranker-guarded-dose-1.json --out experiments/single_result_edit/esci-reranker-guarded-dose-target-1.json
```

**Carry the off-target score replay through the served list.** For the +93 edit, the head audit reconstructs the frozen E5 top-500 of each exposed official-test query. It scores the original MiniLM with just the edited-row readers isolated, then physically scores those reader pairs with the edited checkpoint under the same singleton rule. The other batches cannot read the edited row, so their scores can be carried through exactly. This compares the complete 500-item reranking lists under a matched serving policy. Across **all 119** exposed lists, **two** top-ten lists changed order and **zero** changed membership. The patched title was already in the top ten for both lists and remained there. This sounds much smaller than “119 scores changed” because most of the score movement happened well below the head cutoff. Only **three** of the 1,190 served slots had ESCI judgments, so this is useful evidence on list stability, not a meaningful judgment of off-target relevance. [Full exposed-list replay](esci-reranker-document-replica-head-audit.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_exposure_head.py --cache cache
```

Two alternative guard objectives gave the same lesson. A post-hoc **0.03 target margin floor** plus minimum fit mean picked **+98** (target margin **+0.0353**), with held-out mean/worst changes **0.0331 / 0.1794**, versus **0.0325 / 0.1786** for +93. Fit minimax picked **+115** (target margin about **+0.0017**), improving fit max **0.554 → 0.308** but worsening held-out max to **0.196**. The mean, tail and target buffer are different objectives. These thresholds were exploratory, not an independent replication. [Alternative guard objectives](esci-reranker-guarded-dose-alternatives-1.json) · [physical alternative target replays](esci-reranker-guarded-dose-alternatives-target-1.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_document_exposure.py --cache cache --served --extra-row replica1=18808 --extra-row replica4=12081 --audit-patch experiments/single_result_edit/esci-reranker-near-demote-dose-1.json --guard-dose --guard-margin-record experiments/single_result_edit/esci-reranker-near-demote-float-1.json --out experiments/single_result_edit/esci-reranker-guarded-dose-alternatives-1.json
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --screen-token-limit 96 --physical 2 --near-index 1 --replay-weights-from experiments/single_result_edit/esci-reranker-guarded-dose-alternatives-1.json --guard-replay-keys target_margin_003_then_mean --guard-replay-keys minimax_fit --out experiments/single_result_edit/esci-reranker-guarded-dose-alternatives-target-1.json
```

**Try the float model on the other two reranker misses.** I preserved the same already chosen bad result and rare title row. I screened both signs at 0.125 on all 384 float coordinates, tested four magnitudes (up to 0.75) on the best 16 distinct columns, then materialized the top four proposals. Replica 4 remained **#9**; replica 6 went **#4 → #7**, still inside the top ten. Eight physical trials preserved every other score under standard batching. Switching from quantized to float scoring did not turn these harder cases into one-weight repairs on this budget. [Float replica 4](esci-reranker-near-demote-float-search-4.json) · [float replica 6](esci-reranker-near-demote-float-search-6.json).

```sh
for i in 4 6; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --physical 0 --near-index "$i" --float-search --out "experiments/single_result_edit/esci-reranker-near-demote-float-search-$i.json"
done
```

**Label coverage is a separate limitation.** I checked all **157,986** titled products paired with these official-test queries and excluded every product already in the sampled catalog. None of those other labeled titles read row 18808. This patch’s lexical rarity helped within-list locality, but the official labels provide no out-of-catalog evidence that it fixes a broader class of semantic errors. [Out-of-catalog label coverage audit](esci-reranker-judged-reader-audit.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_judged_reader_audit.py --cache cache
```

**Float combinations can help one of the harder cases.** I kept one amplitude per promising column from the bounded float scan, took the ten best distinct columns, then expanded supports in a width-three beam against the fixed float cutoff. In replica 4, 2 and 4 floats reached #9 and #10, and eight floats reached **#11** with a **+0.038** margin and no other score changes in the ordinary batched float model. Replica 6 did not leave the top ten (best #10 at four floats). This beam compares some splits of the budget, not every possible subset or dose. [Float beam replica 4](esci-reranker-near-demote-float-beam-4.json) · [float beam replica 6](esci-reranker-near-demote-float-beam-6.json).

```sh
for i in 4 6; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --physical 0 --near-index "$i" --float-search --float-beam --out "experiments/single_result_edit/esci-reranker-near-demote-float-beam-$i.json"
done
```

**Reduce the successful float support.** I enumerated all **256** fixed-dose subsets of replica 4’s successful eight coordinates. The smallest tested support with a positive margin had **five** floats; every subset with at most four failed at its seeded amplitudes. I then scaled the selected support down over a fixed grid. A **0.75** multiplier on the five chosen values still moved **9 → 11**, with the other 499 scores exact, using ordinary float batches. It only cleared the cutoff by **0.00143**, so the negligible margin is a tradeoff for shrinking the edit. This does not prove five is the global minimum when changing amplitudes or picking different coordinates. [All subset margins and the physical five-float recipe](esci-reranker-near-demote-float-prune-4.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --physical 0 --near-index 4 --float-search --float-prune-from experiments/single_result_edit/esci-reranker-near-demote-float-beam-4.json --out experiments/single_result_edit/esci-reranker-near-demote-float-prune-4.json
```

### What transferred to WANDS?

I repeated target selection on a second retail dataset rather than assuming the ESCI row or coordinates would transfer. The first eight held-out WANDS queries were chosen by a fixed hash. Seven had no judged Irrelevant in the frozen MiniLM top ten; the other had a judged Irrelevant at #1. Eight float changes moved it to **#6**, not out, and all other scores matched exactly.

I then formed a distinct *enriched* cohort of **74 of 352** held-out WANDS queries with at least one judged Irrelevant in the original **E5** top ten, and used its first four hash-sorted queries. In the **float** reranker, one target was outside the top ten already, one target's best token row was shared by other pairs and therefore ineligible, one #1 target remained in, and one **#9** target left the top ten with a single float. The selected **[11753, 157] −0.125** crossed the true float cutoff, ranked **#12** under physical replay, and changed none of the 499 other scores under ordinary batching. Two other coordinates at the same magnitude also succeeded, so the first is not a unique explanation.

In the **int8** graph, the case that was already outside the float top ten still had a judged Irrelevant at **#10**. The singleton selector compared signed probes against the frozen routed cutoff; the best coarse proposal used **[11761, 110] +135**. An exhaustive sweep at that coordinate picked **+1**, changing the stored byte from **120 to 121**. It moved the bad result **10 → 12**, reduced known Irrelevants **3 → 2**, kept **six** judged Exact items and preserved the other 499 scores. This is the smallest possible nonzero byte edit at that coordinate, not evidence of exact global scope. [WANDS float census](wands-reranker-float-census.json) · [int8 selection](wands-reranker-enriched-int8-2.json) · [full byte sweep](wands-reranker-enriched-dose-2.json).

```sh
for i in 0 1 2 3 4 5 6 7; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --physical 0 --wands-index "$i" --float-search --float-beam --out "experiments/single_result_edit/wands-reranker-float-$i.json"
done
for i in 0 1 2 3; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --physical 0 --wands-index "$i" --wands-enriched --float-search --float-beam --out "experiments/single_result_edit/wands-reranker-enriched-float-$i.json"
done
PYTHONPATH=. python experiments/single_result_edit/collect_wands_reranker.py
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --wands-index 2 --wands-enriched --isolate-row-readers --isolated-screen --initial-step 64 --cap 255 --proposals 32 --float-search --out experiments/single_result_edit/wands-reranker-enriched-int8-2.json
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --wands-index 2 --wands-enriched --isolate-row-readers --isolated-screen --physical 0 --dose-from experiments/single_result_edit/wands-reranker-enriched-int8-2.json --out experiments/single_result_edit/wands-reranker-enriched-dose-2.json
```

**The candidate support mattered more than the parameter count.** On the harder WANDS #1 float target, widening the support pool from the ten best columns to sixteen found a better eight-float recipe (**#13** instead of **#6**) even before spending the larger budget. The full sixteen-float recipe regressed to **#5**, so more edits were not inherently better. I enumerated the 256 fixed-dose subsets of the successful eight: the best five-float subset still missed by **0.0216**, while six passed. Scaling that six-float recipe to **0.75** still moved **#1 → #11** with all other scores exact. This is minimal within the tested support at its seeded doses, not an exhaustive search over the entire embedding table. [Wider beam](wands-reranker-float-wide-6.json) · [subset sweep and physical weights](wands-reranker-float-prune-6.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --physical 0 --wands-index 6 --float-search --float-beam --float-beam-max 16 --out experiments/single_result_edit/wands-reranker-float-wide-6.json
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --screen-token-limit 96 --physical 0 --wands-index 6 --float-search --float-prune-from experiments/single_result_edit/wands-reranker-float-wide-6.json --out experiments/single_result_edit/wands-reranker-float-prune-6.json
```

**What changes outside that WANDS query?** Of the 351 other held-out queries, **77** produced at least one candidate pair that reads row 11761. I replayed the **74** with at most eight reading pairs; three higher-exposure lists were excluded from this full-head pass. The edit changed **147** pair scores and **one** top-ten ordering, with **no** membership changes. WANDS had labels on **642 of 740** audited top-ten slots, much denser than the ESCI off-target replay. The totals for judged Exact (**257**) and Irrelevant (**39**) stayed the same. These results apply to the stated lists and serving route. [WANDS cross-query head audit](wands-reranker-enriched-exposure-2.json).

**Text robustness cannot be inferred from token-row locality.** On the original WANDS candidate list, changing capitalization and spacing produced the same token IDs, score delta and **10 → 12** fix. Appending a question mark or prefixing “show me” preserved a baseline rank-10 failure but the +1 edit no longer crossed the cutoff. In the latter case it slightly *raised* the target score. Three additional short wrappers put the item outside the top ten before the edit, so those are stability checks rather than repaired failures. This is an audit of the same product and candidate list, not a fresh end-to-end retrieval test. [Fixed-list wording controls](wands-reranker-enriched-variants-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_exposure.py --cache cache --head
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_exposure.py --cache cache --variants --out experiments/single_result_edit/wands-reranker-enriched-variants-2.json
```

**Fit the dose to several ways of asking the same thing.** I kept the chosen WANDS coordinate fixed and swept the stored values against the original, question-mark, and “show me” cutoffs jointly. Of 256 possible values, **71** worked on all three screens. I picked the smallest absolute passing step, **+47**, and physically replayed it. The three rank-10 errors moved to **15, 13, and 12**, respectively, with no other pair scores changing under matched selective routing. The minimum shared target margin was **0.181**. Six wording checks did not select the dose, but their baselines already put the target outside the top ten. They show no regressions on those phrasings, not independently generalized repairs. [Joint wording-dose search](wands-reranker-robust-dose-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_robust_dose.py --cache cache
```

Physically replaying **+47** on the same **74** exposed WANDS lists gave the same *aggregate* head stability as +1: **147** changed pair scores, **one** reordered top ten, **zero** membership changes, and the same known judgment totals. This is a matched comparison of the two doses, not a claim that their individual score changes or head orderings were identical. The same three high-exposure lists were excluded. [External replay of jointly selected dose](wands-reranker-robust-exposure-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_exposure.py --cache cache --head --robust-dose-record experiments/single_result_edit/wands-reranker-robust-dose-2.json --out experiments/single_result_edit/wands-reranker-robust-exposure-2.json
```

**Promotion is a distinct target-selection problem.** I preselected the highest-ranked judged Exact outside the frozen top ten, not a result with a favorable discovered weight effect. In the first four enriched WANDS queries, none had a judged Exact at ranks 11–40. I broadened the diagnostic to ranks 11–100 and allowed judged Partial or Irrelevant in the original head. Seven of the first eight queries still had no eligible Exact, and the remaining target's best title-token row was also read by one other candidate. An unscoped weight trial therefore did not meet the same-list locality bar. This is target scarcity in the sampled slice, not eight failed weight searches. [Promotion opportunity census](wands-reranker-promotion-census.json).

```sh
for i in 0 1 2 3; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --catalog-guard --screen-token-limit 96 --physical 2 --wands-index "$i" --wands-enriched --wands-promote --isolate-row-readers --isolated-screen --float-search --float-beam --out "experiments/single_result_edit/wands-reranker-promotion-$i.json"
done
for i in 0 1 2 3 4 5 6 7; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --catalog-guard --screen-token-limit 96 --physical 2 --wands-index "$i" --wands-enriched --wands-promote --wands-promotion-limit 100 --wands-promote-partial --isolate-row-readers --isolated-screen --float-search --float-beam --out "experiments/single_result_edit/wands-reranker-promotion-wide-$i.json"
done
PYTHONPATH=. python experiments/single_result_edit/collect_wands_reranker.py --promotion
```

**Test explicit pair scope when a second candidate reads the row.** For the one eligible Exact at **#11**, I kept the original standard-batch cutoff fixed. I screened how an edited singleton score would differ from its original singleton score and added only that model-derived delta to the original batched score for the nominated pair. The largest shortlisted single-byte proposal was **[23751, 204] +120**, physically giving **#4**. A 256-value sweep at the same coordinate found **+2** as the smallest successful value: **#11 → #7**, one head replacement, known Exact **2 → 3**, no change to known Irrelevant count, and no change to any of the other 499 scores. This was a pair-keyed deployment, not a global checkpoint guarantee.

The identical **+2** weight under unscoped standard batching instead moved **#11 → #12** and changed **47** other scores. Isolating both row readers, but applying the changed checkpoint to both, moved the target **#14 → #11** against that routing's baseline and changed **one** other score. Target-only routing and global checkpoint replacement answer different questions. [Scoped search](wands-reranker-promotion-scoped-7.json) · [dose sweep](wands-reranker-promotion-scoped-dose-7.json) · [standard](wands-reranker-promotion-standard-7.json) · [isolated readers](wands-reranker-promotion-split-7.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --catalog-guard --screen-token-limit 96 --physical 4 --wands-index 7 --wands-enriched --wands-promote --wands-promotion-limit 100 --wands-promote-partial --scoped-pair --isolated-screen --initial-step 32 --cap 255 --beam --out experiments/single_result_edit/wands-reranker-promotion-scoped-7.json
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --catalog-guard --screen-token-limit 96 --physical 0 --wands-index 7 --wands-enriched --wands-promote --wands-promotion-limit 100 --wands-promote-partial --scoped-pair --isolated-screen --initial-step 32 --dose-from experiments/single_result_edit/wands-reranker-promotion-scoped-7.json --out experiments/single_result_edit/wands-reranker-promotion-scoped-dose-7.json
for mode in standard split; do
    extra=""
    if [ "$mode" = split ]; then extra=--isolate-row-readers; fi
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --catalog-guard --screen-token-limit 96 --physical 1 --wands-index 7 --wands-enriched --wands-promote --wands-promotion-limit 100 --wands-promote-partial $extra --replay-weights-from experiments/single_result_edit/wands-reranker-promotion-scoped-dose-7.json --out "experiments/single_result_edit/wands-reranker-promotion-$mode-7.json"
done
```

**A pairwise “swap” did not follow just from fixing one side.** On the same original list I fixed a second target before inspecting parameters: the lowest-ranked judged Irrelevant in the head happened to be **#2**. The one-row singleton demotion search could lower its score by almost **0.9** with one byte and by **1.39** with eight, but it remained #2. I then physically applied the best observed negative single byte **[25213, 165] +128** jointly with the positive **[23751, 204] +2**. The scoped composition changed just the two intended logits, kept the other 498 exact, and narrowed the Exact-minus-Irrelevant score gap **−3.495 → −2.495**. It still did not reverse the pair or expel the bad item. Known Exact in the head rose from two to three, entirely attributable to the promotion. [Negative search](wands-reranker-demotion-scoped-7.json) · [factorial replay, including each edit separately](wands-reranker-pair-swap-7.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --catalog-guard --screen-token-limit 96 --physical 4 --wands-index 7 --wands-enriched --demote --scoped-pair --isolated-screen --initial-step 32 --cap 255 --beam --out experiments/single_result_edit/wands-reranker-demotion-scoped-7.json
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_pair_swap.py --cache cache
```

**The reported coordinate was not uniquely necessary.** To check how much the signed shortlist mattered on the two preselected WANDS errors, I swept every legal signed coordinate within the same already-selected row at absolute steps **1, 2, and 8**. With a one-step budget, **243 of 768** signed perturbations passed the demotion screen across 212 distinct columns, and **124 of 768** passed the scoped promotion screen across 118 distinct columns. I physically replayed the two strongest screened coordinates at each budget. For example, **[11761, 204] +1** demoted the first result **#10 → #15**, and **[23751, 223] −1** promoted the second **#11 → #6** under exact pair scope, with zero other score changes in both. A dose sweep restricted to the earlier promotion column found +2, so that was a *per-coordinate* minimum, not the minimum edit across the row. Screened counts are not claimed as 100%-verified physical passes. In these cases the error, row, inference path, and cutoff mattered; many individual columns could work. [Demotion coordinates](wands-reranker-coordinate-control-down.json) · [promotion coordinates](wands-reranker-coordinate-control-up.json).

```sh
for direction in down up; do
    if [ "$direction" = down ]; then
        case_flags="--wands-index 2 --demote --isolate-row-readers"
    else
        case_flags="--wands-index 7 --wands-promote --wands-promotion-limit 100 --wands-promote-partial --scoped-pair"
    fi
    PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --catalog-guard --screen-token-limit 96 --physical 0 --wands-enriched $case_flags --isolated-screen --coordinate-control 1 --coordinate-control 2 --coordinate-control 8 --out "experiments/single_result_edit/wands-reranker-coordinate-control-$direction.json"
done
```

**Tiny does not mean robust.** I took every one-step signed change on all 384 columns of the WANDS demotion row and required a pass on all three previously specified wording contexts. The original wording admitted **243** candidates, the question-mark version **one**, and “show me” **28**. There was **no common one-step edit**. Moving to another coordinate cannot make this one-step constraint robust on all three fixed versions, even though the original case alone has many workable coordinates. [Joint one-step coordinate census](wands-reranker-robust-coordinate-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_robust_dose.py --cache cache --joint-coordinates --out experiments/single_result_edit/wands-reranker-robust-coordinate-2.json
```

**A one-step edit can mostly be a property of the quantized graph.** I replayed the WANDS **[11761, 110]** change in the matching published float graph using the same effective embedding increment, **+0.0056855**. The quantized score shifted **−0.2520** while the float score shifted only **−0.00782**, and the float target stayed at **#13**. Across the 135 adjacent positive-axis comparisons, the float score never rose while stepping in the demotion direction, but the quantized score rose **67** times. The two exports start from different scores, so this is a response comparison rather than a same-baseline rank claim. It does not isolate which individual rounding operation contributed to the difference. [Equal-amplitude float control](wands-reranker-one-step-float-control-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_token_edit.py --cache cache --document-row --demote --catalog-guard --isolate-row-readers --isolated-screen --screen-token-limit 96 --physical 0 --wands-index 2 --wands-enriched --float-steps 1 --float-steps 2 --float-steps 47 --float-from experiments/single_result_edit/wands-reranker-enriched-dose-2.json --out experiments/single_result_edit/wands-reranker-one-step-float-control-2.json
```

The joint coordinate screen also tested **±2, ±4, and ±8** on every legal column of the same row. None of those amplitude levels crossed all three fit cutoffs on any one coordinate. This is evidence about the stated discrete levels, not an interpolation bound: the dose curve can be nonmonotone. [Small-amplitude joint scan](wands-reranker-robust-coordinate-multistep-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_robust_dose.py --cache cache --joint-coordinates --joint-steps 2 --joint-steps 4 --joint-steps 8 --out experiments/single_result_edit/wands-reranker-robust-coordinate-multistep-2.json
```

**Lock both doses, then look for held-out wording that still fails.** I ran 13 new fixed punctuation/wrapper cases without reselecting the weight. Five placed the known bad result in their baseline top ten. The minimum original **+1** fixed **two of five**; the joint fit **+47** fixed **three of five**, gaining the parenthesized case but still failing the exclamation-mark and “show” variants. Neither dose introduced a top-ten appearance among the other eight. This is limited evidence of better wording transfer on the one fixed candidate list, not a general query or catalog guarantee. [Minimum-dose holdout](wands-reranker-robust-variants-minimum-2.json) · [joint-dose holdout](wands-reranker-robust-variants-joint-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_exposure.py --cache cache --variants --variants-extended --out experiments/single_result_edit/wands-reranker-robust-variants-minimum-2.json
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_exposure.py --cache cache --variants --variants-extended --robust-dose-record experiments/single_result_edit/wands-reranker-robust-dose-2.json --out experiments/single_result_edit/wands-reranker-robust-variants-joint-2.json
```

**Verify the low-amplitude region rather than assuming smooth interpolation.** I filled in all untested absolute steps through 16. Across **12,288** signed column-and-step choices on the fixed WANDS row, **none** passed all three fitted contexts. This is now an exhaustive result for one changed byte in that row and `|step| ≤ 16`, not across all model parameters. I also screened a different shape: a width-five beam of 2–4 bytes fixed at magnitude eight, shortlisting both the best worst-context moves and the best moves for each individual context. The 24-direction shortlist gave **276**, **107**, and **101** combinations by support size. No candidate passed all three. The best two-byte recipe focused on the original and “show me” but left the question-mark case in the head. Physical replay confirmed the failed joint criterion rather than only reporting surrogate scores. [Steps 3–10 not previously probed](wands-reranker-robust-coordinate-lower-2.json) · [steps 11–16](wands-reranker-robust-coordinate-upper-2.json) · [joint sparse beam](wands-reranker-robust-coordinate-beam-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_robust_dose.py --cache cache --joint-coordinates --joint-steps 3 --joint-steps 5 --joint-steps 6 --joint-steps 7 --joint-steps 9 --joint-steps 10 --out experiments/single_result_edit/wands-reranker-robust-coordinate-lower-2.json
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_robust_dose.py --cache cache --joint-coordinates --joint-steps 11 --joint-steps 12 --joint-steps 13 --joint-steps 14 --joint-steps 15 --joint-steps 16 --out experiments/single_result_edit/wands-reranker-robust-coordinate-upper-2.json
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_robust_dose.py --cache cache --joint-coordinates --joint-steps 8 --joint-beam --out experiments/single_result_edit/wands-reranker-robust-coordinate-beam-2.json
```

**Find a minimum across coordinates, not just within a chosen coordinate.** Starting at amplitude 17, I checked the most selective fit context first (question mark), then “show me” and the original wording; any failure rejects the proposal without changing the feasible set. I tried every legal signed coordinate at each amplitude and stopped only after completing the first amplitude with a pass. Across amplitudes **1–24** this covered **18,432** signed column-and-step choices in the one preselected row. Amplitudes through 23 had no common solution. Exactly **one** proposal passed all three screens at 24: **[11761, 176] −24**. It physically moved the three rank-10 results to **12, 11, and 11**, with the other 499 scores unchanged in each replay. The earlier fixed coordinate required **+47**; jointly choosing coordinate and dose reduced the absolute step while changing the same number of parameters. This minimum is conditional on the selected token row, checkpoint, three fixed contexts and serving route. [Gated exhaustive search and replay](wands-reranker-robust-coordinate-gated-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_robust_dose.py --cache cache --joint-from 17 --joint-to 46 --out experiments/single_result_edit/wands-reranker-robust-coordinate-gated-2.json
```

**The smaller fitted dose did not retain the larger dose's held-out advantage.** With coordinate 176 at −24 locked, I repeated exactly the same 13 wording checks and 74 exposed-list comparisons used for coordinate 110. It corrected **two of the five** held-out phrasings that still had the bad item in the original top ten, matching +1 and trailing +47 (**three of five**). None of the eight already-correct checks regressed past the cutoff. The 74-list audit was identical at the aggregate level (147 changed scores, one reordered top ten, no membership changes, unchanged judgment totals); three high-exposure lists remained outside the replay. Minimum fitted dose and wording generalization are different selection objectives. [Locked comparison](wands-reranker-robust-coordinate-heldout-2.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_exposure.py --cache cache --head --variants --variants-extended --robust-dose-record experiments/single_result_edit/wands-reranker-robust-coordinate-gated-2.json --out experiments/single_result_edit/wands-reranker-robust-coordinate-heldout-2.json
```

**Count the opportunities before searching for weights.** I screened the entire 74-query WANDS cohort pre-enriched by a judged Irrelevant in E5's top ten, not just the first four. In the frozen MiniLM reranking stage, 53 of those lists still had a judged Irrelevant in the head. The lowest-ranked judged Irrelevant had at least one title-only row read by no other list item in 30 cases. Only **8 of the 74** met both this lexical isolation requirement and a predeclared margin of at most **0.30** logits above the original #11 (3 at most 0.10). This is the opportunity count before editing, not a success rate. [WANDS opportunity census](wands-reranker-opportunity.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_opportunity.py --cache cache
```

**Apply one declared search protocol to every eligible error.** In all eight of the enriched WANDS cases with a cutoff gap at most 0.30 and an exclusive title row, I first matched the batching policy with the original checkpoint. In **four**, the bad result already fell out of the head when routing changed, so there was no weight repair to claim. In the remaining **four**, a signed ±1/±8 search over up to two target-only rows found a physical one-byte edit that demoted the selected result with **zero** other score changes relative to the matched baseline.

I used the same directional budget on the other **12** near-cutoff cases with shared rows, but applied the physically measured singleton score difference only to the known query–product pair, against the original standard-batch list. All **12** moved outside the top ten. The other scores are held fixed by the serving policy, not by a globally harmless checkpoint. These are repairs to selected judged Irrelevants; they do not establish better aggregate relevance for the replacement candidates. [Unkeyed matched-routing cohort](wands-reranker-batch-repair.json) · [explicitly pair-keyed cohort](wands-reranker-batch-pair-keyed.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_batch_repair.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_batch_repair.py --cache cache --pair-keyed --out experiments/single_result_edit/wands-reranker-batch-pair-keyed.json
```

**Check what fills the freed slot.** All 16 physically repaired lists lost their named judged Irrelevant, but **nine of the replacements were also judged Irrelevant**. Of the other seven entrants, **two were Exact, four Partial and one unjudged**. The separate routing-only comparison swapped four judged Irrelevants for four other judged Irrelevants. Thus an intervention can succeed on the named pair without improving the served set. If every other score is frozen, the replacement is determined by the first item below the original cutoff; a quality-aware swap must pick a worthwhile replacement too. [Replacement-label replay](wands-reranker-replacement-quality.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_replacement_quality.py --cache cache
```

**Local wins did not survive a global checkpoint swap.** I composed the first successful byte from each of the 16 WANDS repairs into one checkpoint. They were all one-step changes, at 16 distinct tensor coordinates. I scored the same 74 original candidate lists two ways, against the original standard-batch baseline:

| Deployment | Named bad items demoted | Untargeted head membership changes | Untargeted scores changed |
|---|---:|---:|---:|
| Replace the checkpoint globally | 5 of 16 | 21 of 58 | 19,997 |
| Apply the same checkpoint's singleton score difference only to known pairs | 16 of 16 | 0 of 58 | 0 |

In the pair-keyed policy, the 16 target lists gained two known Exact slots and lost seven known Irrelevant slots in aggregate. This is a serving-policy comparison on the same fitted targets, not evidence of a generally better checkpoint. The globally applied edits can change quantization context and scores on queries that never selected a weight. [Stacked deployment replay](wands-reranker-stack.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_stack.py --cache cache
```

**Choose the replacement before optimizing the second edit.** Among the nine repaired lists that would otherwise admit another judged Irrelevant, all nine have a judged Partial outside the head within the fixed 500, and six have a judged Exact there too. The nearest judged Exact was within the original reranker's top 100 in every one of those six cases. The score gaps varied substantially: the closest Exact on one list needs only **0.081** relative to the original #11, while another needs **3.204**. These are annotated opportunities, not successful promotions. [Judged replacement opportunity](wands-reranker-swap-opportunity.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache
```

**Make a better item take the slot, not merely remove a worse one.** In the nine bad-replacement cases, I preselected the nearest judged Exact when available, otherwise the nearest Partial. I kept the already-verified demotion byte and screened a second byte on up to two title token rows read by the positive pair but not the negative pair. For each row I checked every legal signed coordinate at step sizes 1, 8, 32 and 96, stopping at the first size with a candidate crossing the frozen matched #11 margin. I replayed the two strongest proposals physically as a two-byte checkpoint, applying its score deltas only to the two nominated pairs.

This gave **five of nine** verified quality swaps: **two Exact and three Partial** replaced the judged Irrelevant. The other four preselected Exact cases did not cross the cutoff under the tested budget. No other scores moved under the pair-keyed policy. The outcome shows why the selection objective includes both the final winner's known grade and the actual slot cutoff. [Quality-aware physical swaps](wands-reranker-quality-swaps.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --edit --out experiments/single_result_edit/wands-reranker-quality-swaps.json
```

**Fallback and candidate-pool transfer.** For the four primary Exact cases that failed, fixing the demotion byte and searching against the nearest judged Partial rescued **two of four** more lists. With this explicit two-tier policy the total is **seven of nine** known better replacements, two Exact and five Partial, in the fixed WANDS cohort. The fallback uses the already-known primary failures, so it is not independent evidence.

I then froze the first five successful recipes, swapped the first-stage retriever from E5 to BGE, and kept the MiniLM reranker, texts and pair scopes the same. **Four of five** BGE candidate lists contained both selected items; all four had the same error and all four were repaired, with no other score changes. The fifth lacked at least one item and could not be tested as-is. This is transfer to a new candidate list, not to a new query, new labels or a different reranker. [Partial fallback](wands-reranker-quality-swaps-partial-fallback.json) · [BGE transfer](wands-reranker-quality-swap-bge-transfer.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --edit --partial-fallback experiments/single_result_edit/wands-reranker-quality-swaps.json --out experiments/single_result_edit/wands-reranker-quality-swaps-partial-fallback.json
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --transport experiments/single_result_edit/wands-reranker-quality-swaps.json --out experiments/single_result_edit/wands-reranker-quality-swap-bge-transfer.json
```

**The missing BGE item was the bad one.** In the original missing-item control, BGE ranked the known Irrelevant **759th** and the better product **3rd**, so there was no reason to inject the bad item. The better product still reranked to **#22** under MiniLM. Applying only its locked promotion effect moved it to **#9** with no other score changes.

I extended the BGE replay to all seven successful recipes, including the two Partial fallbacks. Six BGE lists contained both items. Five still had the exact same error (bad in the head, better item outside), and all five reached the intended state. In the sixth, the bad item was already outside; the better item moved from **#11 to #6**. Including the promotion-only case above, all seven reached the intended head under their stated pair routing. This is conditional on the same query/product pair and does not test a different reranker. [First-stage diagnosis](wands-reranker-quality-swap-bge-admission.json) · [all seven on BGE](wands-reranker-quality-swap-bge-expanded.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --transport experiments/single_result_edit/wands-reranker-quality-swaps.json --transport-fallback experiments/single_result_edit/wands-reranker-quality-swaps-partial-fallback.json --allow-known-admission --out experiments/single_result_edit/wands-reranker-quality-swap-bge-expanded.json
```

**Candidate-pool transfer was stronger than wording transfer.** I replayed the same seven successful two-byte recipes on fixed E5 candidate IDs, under ordinary matched baseline scoring per wording. The original and uppercase queries preserved all seven repairs. There were **seven** still-present baseline errors across the new question-mark, “show me”, and exclamation variants. Only **one of those seven** was fixed. One exclamation variant that was already in the intended state regressed. The bytes were never refit and there are no independently assigned labels for the variants. This is direct evidence that even a repair that survives another candidate retriever can fail on a modest input change. [Locked wording replay](wands-reranker-quality-swaps-wording-control.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --transport experiments/single_result_edit/wands-reranker-quality-swaps.json --transport-fallback experiments/single_result_edit/wands-reranker-quality-swaps-partial-fallback.json --wording-control --out experiments/single_result_edit/wands-reranker-quality-swaps-wording-control.json
```

**Spend a larger parameter budget only on the remaining failures.** I revisited the two Partial targets that still failed after the one-promotion-byte fallback. Keeping the demotion byte fixed, I kept twelve strong signed coordinate/dose proposals and expanded distinct supports with a width-three beam against the actual cutoff. The #22 Partial became **#5** with two promotion bytes (three edits total), while the named Irrelevant became **#13**. The #124 Partial started more than **six** logits below the needed margin; even eight promotion bytes left it **#120**. The full policy consequently achieved a known better replacement in **eight of nine** selected cases (two Exact, six Partial), without changing other pair scores under explicit routing. The larger search is only evaluated on the two previous failures, not a fresh cohort. [Physical continuation](wands-reranker-quality-swaps-stragglers.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --edit --partial-fallback experiments/single_result_edit/wands-reranker-quality-swaps.json --failed-after experiments/single_result_edit/wands-reranker-quality-swaps-partial-fallback.json --promotion-beam --out experiments/single_result_edit/wands-reranker-quality-swaps-stragglers.json
```

**Refit the pair objective, not two separate fixes.** On one of the wording failures, I kept both previously selected coordinates but swept their stored values jointly on the original and question-mark inputs. The two rows did not read across the two nominated pairs in those contexts, so I could get each target's response curve by scoring 256 singleton doses and compare the **65,536** combinations without mixing contexts in an inference batch. For the new good item to enter, it must exceed the tenth-best other item. To leave the bad item out, its score must be below both the ninth-best other item and the good item's new score. I minimized total absolute byte movement among recipes passing those inequalities on both fit versions.

The chosen recipe used **zero** change to the old demotion byte and **+7** on the old promotion byte **[2396, 365]**. Physical replay moved the pair from **bad #10 / good #12** to **#11 / #10** in both fitted versions, leaving the other 498 scores exact. The refit also avoided the old recipe's regression on the already-correct exclamation version. It did not create any new gains on the other unused variants. This is a retrospective single-pair pilot with fixed coordinates, not proof that wording generalization is solved. [Joint wording grid](wands-reranker-quality-swap-wording-refit-pilot.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --transport experiments/single_result_edit/wands-reranker-quality-swaps.json --wording-control --wording-refit 2 --out experiments/single_result_edit/wands-reranker-quality-swap-wording-refit-pilot.json
```

Two additional previously observed question-mark failures narrowed the conclusion. In one, the fixed-coordinate grid found **23** compatible dose pairs; the smallest selected pair (**+2, −112**) physically fixed both fit wordings, but did not fix the three unused phrasings that still showed the error. In the other, no dose pair passed both fits anywhere in the 256 × 256 grid. Together with the pilot, **two of three** selected failures could be refit on their existing coordinates, and neither supplied evidence of independent wording generalization. [Refit case 0](wands-reranker-quality-swap-wording-refit-0.json) · [refit case 5](wands-reranker-quality-swap-wording-refit-5.json).

```sh
for i in 0 5; do
    PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --transport experiments/single_result_edit/wands-reranker-quality-swaps.json --wording-control --wording-refit "$i" --out "experiments/single_result_edit/wands-reranker-quality-swap-wording-refit-$i.json"
done
```

**Full fixed-coordinate wording census.** I applied the same grid to all seven initial successful recipes rather than reporting only the pilots. **Four of seven** had a physically verified dose that achieved the target state on both the original and question-mark versions. One used only one nonzero byte. Three had no passing dose combination on their existing coordinates.

For the four refittable cases, the refit fixed all four question-mark versions (the locked recipe fixed one). On the **14** unused wording checks where the baseline was not in the desired state, both recipes achieved the goal **three times**. The refit avoided one regression on an already-correct variant, but did not increase the number of unused wording fixes. Wording diversity in the fitting set helped those fitted inputs; this benchmark does not show general wording robustness. [Full wording refit census](wands-reranker-quality-swap-wording-refit-all.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --transport experiments/single_result_edit/wands-reranker-quality-swaps.json --transport-fallback experiments/single_result_edit/wands-reranker-quality-swaps-partial-fallback.json --wording-control --wording-refit-all --out experiments/single_result_edit/wands-reranker-quality-swap-wording-refit-all.json
```

**The wording refit was not a free gain on a different candidate pool.** Of the four refits fitted on E5 lists, three retained both nominated products when I switched candidate retrieval to BGE. On those three BGE lists the old recipe reached the intended state on **three** original wordings; the refit reached it on **two**. The refit added one goal outcome each on the question-mark and exclamation variants (from zero), but neither was the exact original bad-in/good-out pattern before the edit. “Show me” stayed one of three. The cutoff and context changed independently; neither recipe strictly dominated the other. [BGE × wording replay](wands-reranker-quality-swaps-bge-wording-refits.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --transport experiments/single_result_edit/wands-reranker-quality-swaps.json --transport-fallback experiments/single_result_edit/wands-reranker-quality-swaps-partial-fallback.json --transfer-refits experiments/single_result_edit/wands-reranker-quality-swap-wording-refit-all.json --out experiments/single_result_edit/wands-reranker-quality-swaps-bge-wording-refits.json
```

**Repeat the opportunity count on an independent dataset slice.** In the fixed 256-query ESCI official-test slice, 84 lists met the same first-stage enrichment rule. Of those, 79 had a judged Irrelevant in the frozen MiniLM head and 60 of the chosen unwanted items had a title row not read by another candidate. **14 of the 84** met the same title isolation and 0.30-logit gap rule (four at 0.10). Available labels covered 699 of the 840 enriched head slots. This is a frozen ESCI slice with a sampled catalog, not a direct estimate for all retail searches. [Independent ESCI opportunity census](esci-reranker-opportunity.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_esci_rerank_opportunity.py --cache cache
```

**Replay the same declared one-byte search in held-out ESCI.** All 14 isolated, near-cutoff cases from the opportunity census were tested using the same two-row, signed ±1/±8 budget as in WANDS. **Four of the 14** no longer had the error after matching the batching policy alone. Of the **ten** errors still present, **seven** were physically demoted with one byte and no other scores changing; the other three had no passing proposal at this budget. All seven successes used one stored step. This transfers the selection procedure to a different public retail benchmark; the coordinates were selected afresh for each case, and the claim is limited to the matched candidate lists. [Full independent ESCI replay](esci-reranker-batch-repair.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_batch_repair.py --cache cache --esci --out experiments/single_result_edit/esci-reranker-batch-repair.json
```

**Replacement quality also differs across benchmark slices.** On the seven verified isolated-row ESCI demotions, the entrants were **three Exact, one Complement, one judged Irrelevant and two unjudged**. Known Irrelevant slots fell **18 to 12** and known Exact rose **34 to 37** under the matched baseline. The two unjudged entrants are not counted as wins. The separate routing-only comparison was made across all 14 eligible lists. These held-out cases exercise a fixed selection protocol, but the actual coordinates still use the selected errors. [ESCI labeled replacement replay](esci-reranker-replacement-quality.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_replacement_quality.py --cache cache --esci --out experiments/single_result_edit/esci-reranker-replacement-quality.json
```

**Screen ranks 501–2,000 for hits that survive the actual reranker.** Across all 256 ESCI test queries in the sampled catalog, 35 had a judged Exact at E5 ranks 501–2,000, totaling **51** known misses. I scored each frozen original top-500 set and its known misses together exactly once, then tested replacing the original #500 with each Exact in turn while preserving common scores. Only **one of the 51** entered MiniLM's head: the item at **E5 rank 538** became **reranker rank 7**, adding one known Exact slot. This is counterfactual admission, not a learned first-stage change. The result defines which error to attempt repairing rather than picking a convenient first-stage crossing. [Held-out 2,000-to-500 admission sweep](esci-reranker-wide-admission.json).

In the separate ESCI case where demotion admitted another Irrelevant, the closest judged Exact needed **1.548 logits** above its observed score to pass the matched #11 cutoff. No one-promotion-byte candidate worked among 6,142 bounded probes. This is one failed bounded search, not lack of a worthwhile candidate. [ESCI quality-swap attempt](esci-reranker-quality-swap.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/reranker_esci_wide_admission.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/reranker_wands_swap_opportunity.py --cache cache --esci --edit --out experiments/single_result_edit/esci-reranker-quality-swap.json
```

**Select by downstream value, then change the retriever.** I chose the sole useful admission in the 51-candidate sweep before searching E5 weights. The matching query had no eligible token row absent from every catalog title, so the strict two-sided search correctly skipped it. On the fixed item index, I screened the two least-exposed query token rows by signed finite differences against the cutoff, verified 11 feasible scalar candidates, and wrote the chosen float **[6994, 260] −0.096576** into the real encoder. It moved the judged Exact from **E5 #538 to #500**. Replaying the actual old and new candidate lists with a common MiniLM score map put the new item at **#7**, raising the count of known Exact items in the served top ten **from four to five** (one membership replacement). One of 1,887 other design queries and two of 1,500 reserved queries changed; this is not an exactly isolated global weight. [Physical two-stage result](esci-downstream-selected-edit-query.json) · [stricter no-row gate](esci-downstream-selected-edit-both.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --dataset esci --admission-source experiments/single_result_edit/esci-reranker-wide-admission.json --structural-probe --tokens 2 --shortlist 8 --out experiments/single_result_edit/esci-downstream-selected-edit-query.json
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --dataset esci --admission-source experiments/single_result_edit/esci-reranker-wide-admission.json --structural-probe --tokens 2 --shortlist 8 --require-absent-doc-token --out experiments/single_result_edit/esci-downstream-selected-edit-both.json
```

Moving the same coordinate farther (**−0.122013**) gave a rank buffer **#538 → #490**, with the same frozen MiniLM #7 and known Exact **4 to 5** under exact search. In the independent fixed-index retail audit, all **21 of 7,676** other queries that read the smaller edit's token row changed their top-500 membership; other queries did not read it. There were also **144 indexed title readers**. The shared document encoder is therefore not structurally safe to change in this case. [Buffered edit](esci-downstream-selected-edit-buffered.json) · [external exposure audit](esci-downstream-selected-audit.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/token_embedding_edit.py --cache cache --dataset esci --admission-source experiments/single_result_edit/esci-reranker-wide-admission.json --structural-probe --tokens 2 --shortlist 8 --target-cut 490 --out experiments/single_result_edit/esci-downstream-selected-edit-buffered.json
PYTHONPATH=. python experiments/single_result_edit/token_embedding_full_retail.py --cache cache --dataset esci --source esci-downstream-selected-edit-query.json --out experiments/single_result_edit/esci-downstream-selected-audit.json
```

**The downstream-selected repair survives a moderate IVF budget, not a tight one.** I froze the same 64-cell sampled ESCI index and reran both physical query-side edits. Neither admitted the target at **2, 4, 8 or 16** probed cells. At **32, 48 and 64**, both admitted it, MiniLM placed it **#7**, and the head gained one known Exact under matched union scores. Explicit candidate admission worked even at the smaller probe budgets; that control changes the candidate set, not the model. These are measurements of this frozen index and one chosen error.

I also re-encoded all **144** title readers in matched batches. Doing so moved the smaller edit from exact rank 500 to **484**, and the buffered edit from 490 to **466**, keeping the target at reranker #7. But the document-side score change then reached **all 256** ESCI test query rows, before any matched query-side updates to those other queries. Reindexing improved this target's admission while defeating the broader isolation goal. [IVF and title re-encoding comparisons](esci-downstream-selected-ann.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/esci_downstream_selected_ann.py --cache cache --recipes experiments/single_result_edit/esci-downstream-selected-edit-query.json experiments/single_result_edit/esci-downstream-selected-edit-buffered.json --reindex
```

### Select weights for both admission gates

On the original IVF index, I screened the three least-exposed query token rows (384 coordinates each). Signed finite differences estimated how a coordinate would change two margins: the judged item's similarity versus the exact #500 and its cell's similarity versus the last probed centroid. I shortlisted up to 32 signed directions per row by the larger step predicted to clear both margins, constrained the absolute scalar change to 0.75, and checked the nonlinear query encodings. The final test stored the scalar change in the real ONNX model and replayed the approximate top 500 with matched MiniLM scores. The selected coordinates are empirical levers, not parameters uniquely responsible for the consequence.

| Cells probed | Verified result on the original 64-cell index |
| --- | --- |
| [16](esci-downstream-selected-ann-aware-16.json) | None cleared both gates in this bounded search. |
| [24](esci-downstream-selected-ann-aware-24.json) | Float at **[2373, 99] +0.526255**; exact #538 → #71, target cell #32 → #24, MiniLM #7. Seven other design queries and four reserved queries changed. |
| [28](esci-downstream-selected-ann-aware-28.json) | Float at **[6994, 169] −0.601328**; exact #538 → #462, target cell #32 → #28, MiniLM #7. One other design query and two reserved queries changed. |

Both successful edits increased the known Exact count from **two to five** versus their same-budget approximate baseline. That difference can include other changes in which cells are searched; it is not the marginal gain of admitting this one item. Both increase known Exact from **four to five** under exact search. The larger changes used to clear the cell gate are not equivalent to an isolated pair override.

**Index builds matter.** With the original buffered edit locked, it still recovered the target at 32 probes in two of three alternate builds (977 and 983, not 973), and at 8 or 16 in none. [Alternate index builds](esci-downstream-selected-ann-seeds.json).

```sh
X=experiments/single_result_edit
for p in 16 24 28; do
  PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci \
    --admission-source "$X/esci-reranker-wide-admission.json" --structural-probe \
    --tokens 3 --shortlist 32 --cap .75 --ivf-probes "$p" --out "$X/esci-downstream-selected-ann-aware-$p.json"
done
for seed in 973 977 983; do
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --seed "$seed" \
    --probes 8 16 32 --recipes "$X/esci-downstream-selected-edit-buffered.json" --out "/tmp/buffered-$seed.json"
done
```

**Do the new edits travel, and what else do they change?** I locked both scalars and tested the same query on three alternate IVF builds without refitting. The edit selected at 24 probes still put the item into MiniLM's top ten in **1/3** alternate builds at 24 probes and **3/3** at 28 probes. The less exposed edit selected at 28 probes worked in **1/3** alternate builds at 28 probes. The stronger transfer was therefore not the edit with the fewest unrelated token readers. [Locked transfer](esci-downstream-selected-ann-transfer.json).

In a separate fixed-index audit of **7,676** external ESCI queries, the first edit changed **33** top-500 memberships and the second changed **21** (counting queries whose membership changed, not total items swapped). Those were all queries that read each changed row. The respective rows are also read by **318** and **144** indexed titles. [External-query and title exposure audit](esci-downstream-selected-ann-full-audits.json).

```sh
X=experiments/single_result_edit
for seed in 973 977 983; do
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --seed "$seed" \
    --probes 24 28 32 --recipes "$X/esci-downstream-selected-ann-aware-24.json" \
    "$X/esci-downstream-selected-ann-aware-28.json" --out "/tmp/locked-transfer-$seed.json"
done
for p in 24 28; do
  PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci \
    --source "esci-downstream-selected-ann-aware-$p.json" --out "/tmp/locked-exposure-$p.json"
done
```

**Fit across several index builds.** I took finite differences against the item cutoff and against each cell cutoff across builds 971, 973 and 977. For each signed direction I used its largest estimated distance to a gate, then physically required the item to enter the exact top 500 and the cell to be searched on every fitted index. With three rows, up to 40 signed proposals per row and scalar magnitude capped at 0.75, no candidate passed at [20 probes](esci-downstream-selected-ann-robust-20.json), [24 probes](esci-downstream-selected-ann-robust-24.json) or [28 probes](esci-downstream-selected-ann-robust-28.json). This does not contradict the locked single-build edit that works at 28 across the tested builds: a local slope plus a bounded step search can miss a feasible direction or a narrow, nonmonotone magnitude window.

```sh
X=experiments/single_result_edit
for p in 20 24 28; do
  PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci \
    --admission-source "$X/esci-reranker-wide-admission.json" --structural-probe \
    --tokens 3 --shortlist 40 --cap .75 --ivf-probes "$p" --ivf-seeds 971 973 977 \
    --out "$X/esci-downstream-selected-ann-robust-$p.json"
done
```

**Broader signed-dose search.** To remove the local slope assumption, I evaluated eight fixed nonzero magnitudes per sign from 0.09375 to 0.75, for each of 384 coordinates on the three eligible rows (18,432 perturbations). At 24 probes, **none opened the target cell in all three fitted indexes**. At 28 probes seven did and also passed exact top 500; they all came from the same token row. The selected stored delta **[2373, 99] +0.46875** placed the target cells at **25, 26 and 25** (from 32, 34 and 32), and the item at exact **#76**. It reached MiniLM #7 in the physical replay on the primary index. This grid checks only the given magnitudes, not every possible scalar. [24-probe search](esci-downstream-selected-ann-grid-24.json) · [28-probe physical replay](esci-downstream-selected-ann-grid-28.json).

**How much collateral is hidden by counting changed lists?** On the independent 7,676-query audit, the minimal exact-search edit replaced **136** off-target candidates across 21 queries. The original 24-cell repair replaced **5,007** across 33 queries (median 145 per affected query), and the less exposed 28-cell repair replaced **561** across 21 (median 28). A rare token can make changes infrequent without making them small. These are exact retrieval set differences on a fixed index, not judgments of whether the replacement items got worse. [Off-target candidate replacement counts](esci-downstream-selected-ann-audit-depth.json).

```sh
X=experiments/single_result_edit
for p in 24 28; do
  PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci \
    --admission-source "$X/esci-reranker-wide-admission.json" --structural-probe \
    --tokens 3 --ivf-grid-steps 8 --cap .75 --ivf-probes "$p" --ivf-seeds 971 973 977 \
    --out "$X/esci-downstream-selected-ann-grid-$p.json"
done
PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci --membership-histogram \
  --source esci-downstream-selected-edit-query.json --source esci-downstream-selected-ann-aware-24.json \
  --source esci-downstream-selected-ann-aware-28.json --out "$X/esci-downstream-selected-ann-audit-depth.json"
```

**Lock one physical weight and add another without widening token exposure.** Starting from the previously verified [2373, 99] +0.526255 edit, I tested 6,128 second-coordinate doses on the other 383 scalars in the same row. None made the target's cluster reachable within 24 probes on all three fitted builds. This rules out those anchored combinations, not all two-coordinate repairs. [Anchored two-weight search](esci-downstream-selected-ann-anchored-pair-24.json).

**Audit the original locked edits on three additional seeds.** The original 24-probe edit made the head on one of three fresh builds at 24, two at 28, and all three at 32. The original 28-probe edit made the head on none at 24, one at 28, and two at 32. All are results on the same query; the transfer variable is the index rebuild, not the semantic query. [Fresh confirmation of the original locked edits](esci-downstream-selected-ann-confirmation.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci \
  --admission-source "$X/esci-reranker-wide-admission.json" --structural-probe \
  --ivf-grid-steps 8 --cap .75 --ivf-probes 24 --ivf-seeds 971 973 977 \
  --ivf-anchor "$X/esci-downstream-selected-ann-aware-24.json" \
  --out "$X/esci-downstream-selected-ann-anchored-pair-24.json"
for seed in 991 997 1009; do
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --seed "$seed" \
    --probes 24 28 32 --recipes "$X/esci-downstream-selected-ann-aware-24.json" \
    "$X/esci-downstream-selected-ann-aware-28.json" --out "/tmp/locked-confirm-$seed.json"
done
```

**Locked, independently rebuilt indexes.** The three-build-selected dose was then locked and replayed on four builds whose seeds were not used to fit it (983, 991, 997, 1009). It put the target in MiniLM's top ten in **2/4** builds at 24 probes, **3/4** at 28, and **4/4** at 32. At 28 the missed build was 997. The new dose still replaced **4,949** off-target candidates across 33 of 7,676 independent queries on the fixed exact index. Fitting more index builds did not make the intervention local. [Locked grid replay](esci-downstream-selected-ann-grid-confirmation.json) · [Independent query audit](esci-downstream-selected-ann-grid-audit.json).

```sh
X=experiments/single_result_edit
for seed in 983 991 997 1009; do
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --seed "$seed" \
    --probes 24 28 32 --recipes "$X/esci-downstream-selected-ann-grid-28.json" \
    --out "/tmp/multi-build-grid-confirm-$seed.json"
done
PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci --membership-histogram \
  --source esci-downstream-selected-ann-grid-28.json --out "$X/esci-downstream-selected-ann-grid-audit.json"
```

### A different retriever leaves different repair opportunities

I kept the 256 ESCI test queries, sampled catalog and frozen cross-encoder reranker fixed, then repeated the rank-501–2,000 admission test using the MiniLM **bi-encoder** as the retriever. Of its **55** judged Exact misses, eight entered the cross-encoder top ten on oracle admission; **seven** actually increased its known Exact count. E5 yielded one increase among 51 judged misses. These are opportunities conditional on each retriever's missed candidates, not a comparison of their overall quality.

I attempted all seven MiniLM cases with a single stored word-table float: up to three least-exposed rows, up to 12 signed directions per row chosen by finite difference to the exact #500 cutoff, with absolute changes capped at 0.35. Six physically crossed into the top 500 and increased the reranker's known Exact count. Five of the six left all **1,887** other design queries and **1,500** reserved queries unchanged on the frozen index. The main exception changed 11 reserved candidate sets. The deepest successful target went from **#894 to #500**, then to **#1** in the frozen cross-encoder, after changing **[20099, 31] by −0.3376198709011078**. The **#1004** miss failed this bounded search. No target had an eligible row absent from all sampled item titles, so the strict query-plus-document isolation screen did not attempt any. [Oracle comparison](esci-reranker-wide-admission-minilm.json) · [Physical MiniLM replays](esci-downstream-selected-edit-minilm.json) · [Strict title-exclusion gate](esci-downstream-selected-edit-minilm-both.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/reranker_esci_wide_admission.py" --cache cache --model minilm \
  --out "$X/esci-reranker-wide-admission-minilm.json"
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model minilm \
  --admission-source "$X/esci-reranker-wide-admission-minilm.json" --structural-probe \
  --tokens 3 --shortlist 12 --cap .35 --targets-per-band 8 --out "$X/esci-downstream-selected-edit-minilm.json"
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model minilm \
  --admission-source "$X/esci-reranker-wide-admission-minilm.json" --structural-probe --require-absent-doc-token \
  --tokens 3 --shortlist 12 --cap .35 --targets-per-band 8 --out "$X/esci-downstream-selected-edit-minilm-both.json"
```

| Retriever | Known Exact misses at 501–2,000 | Reach cross-encoder top ten with oracle admission | Increase known Exact count |
| --- | ---: | ---: | ---: |
| [E5](esci-reranker-wide-admission.json) | 51 | 1 | 1 |
| [BGE](esci-reranker-wide-admission-bge.json) | 53 | 3 | 3 |
| [MiniLM bi-encoder](esci-reranker-wide-admission-minilm.json) | 55 | 8 | 7 |

The independent **7,676-query** MiniLM audit found that the #894 repair reached one other query at the fixed index (63 of its 500 candidates replaced). Two smaller edits, for targets at #511 and #595, changed **zero** other query lists in that audit. However, their rows were read by six and 16 indexed titles respectively. The #894 row was read by only one title, but re-encoding that title changed at least one document-side score for all 256 benchmark query rows. The repaired item stayed at exact #500 and cross-encoder #1. In the 64-cell IVF query-only replay, the #894 edit did not admit the target at 8, 16, 24, 32 or 48 probes; it worked at 64. The candidate-admission control found the right reranker result even at eight probes. [Full query audit](esci-downstream-selected-edit-minilm-audit.json) · [Approximate and document-side replay](esci-downstream-selected-edit-minilm-894-ann.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/reranker_esci_wide_admission.py" --cache cache --model bge \
  --out "$X/esci-reranker-wide-admission-bge.json"
PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci --model minilm \
  --membership-histogram --source esci-downstream-selected-edit-minilm.json \
  --out "$X/esci-downstream-selected-edit-minilm-audit.json"
PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model minilm --target-rank 894 \
  --admission "$X/esci-reranker-wide-admission-minilm.json" --probes 8 16 24 32 48 64 \
  --recipes "$X/esci-downstream-selected-edit-minilm.json" --reindex \
  --out "$X/esci-downstream-selected-edit-minilm-894-ann.json"
```

**MiniLM: one stored weight can admit two good products for the same query.** The #627 and #1004 misses are for the same query. The original #627 edit took them to #500 and #807, respectively, producing one more known Exact in the head. For #1004 I screened five token rows, up to 32 signed directions per row and magnitude at most 0.75. A single change **[6212, 194] +0.5012736320495605** moved **#1004 → #500** and **#627 → #291**. Both made the frozen cross-encoder head (#8 and #10), and known Exact rose **from five to seven**. The deeper candidate also made the head at 48 probes (#6); it did not at 32. On the fixed 7,676-query audit, the new edit moved two other lists, with 34 replacements between them. [Wider physical search](esci-downstream-selected-edit-minilm-deep.json) · [Both items, both locked edits](esci-downstream-selected-edit-minilm-siblings.json).

**MiniLM #894: choose for the approximate index, not just exact rank.** The exact-only edit required a full scan. On the original build, a signed finite-difference search against both the item and IVF-cell cutoffs found no passing coordinate at [24 probes](esci-downstream-selected-edit-minilm-894-aware-24.json), recovered cross-encoder #1 using [32 probes](esci-downstream-selected-edit-minilm-894-aware-32.json) with **[16012, 191] −0.6621193885803223**, and also recovered #1 using [48 probes](esci-downstream-selected-edit-minilm-894-aware-48.json) with **[20099, 20] −0.341727614402771**. In the fixed-index audit the 32-probe edit altered seven lists (346 candidates replaced); the 48-probe edit altered just one (47 replaced). On the 256-query target slice, physically re-encoding the one title that reads the 48-probe edit changed scores on all queries, but did **not** change any of the other 255 exact top-500 sets or top-ten retrieval orders. That separates numerical exposure from measured ranking change. [Independent query audit](esci-downstream-selected-edit-minilm-expanded-audit.json) · [Matched title replay](esci-downstream-selected-edit-minilm-894-reindex-collateral.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model minilm \
  --admission-source "$X/esci-reranker-wide-admission-minilm.json" --admission-rank 1004 --structural-probe \
  --tokens 5 --shortlist 32 --cap .75 --out "$X/esci-downstream-selected-edit-minilm-deep.json"
for p in 24 32 48; do
  PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model minilm \
    --admission-source "$X/esci-reranker-wide-admission-minilm.json" --admission-rank 894 --structural-probe \
    --tokens 4 --shortlist 32 --cap .75 --ivf-probes "$p" --out "$X/esci-downstream-selected-edit-minilm-894-aware-$p.json"
done
for r in 627 1004; do
  recipe="$X/esci-downstream-selected-edit-minilm.json"
  if [ "$r" = 1004 ]; then recipe="$X/esci-downstream-selected-edit-minilm-deep.json"; fi
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model minilm \
    --target-rank 1004 --recipe-rank "$r" --siblings --admission "$X/esci-reranker-wide-admission-minilm.json" \
    --probes 32 48 64 --recipes "$recipe" --out "/tmp/esci-minilm-sibling-$r.json"
done
PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model minilm --target-rank 894 \
  --admission "$X/esci-reranker-wide-admission-minilm.json" --probes 32 48 64 \
  --recipes "$X/esci-downstream-selected-edit-minilm.json" "$X/esci-downstream-selected-edit-minilm-894-aware-48.json" \
  --reindex --out "$X/esci-downstream-selected-edit-minilm-894-reindex-collateral.json"
PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci --model minilm --membership-histogram \
  --source esci-downstream-selected-edit-minilm-deep.json --source esci-downstream-selected-edit-minilm-894-aware-32.json \
  --source esci-downstream-selected-edit-minilm-894-aware-48.json --out "$X/esci-downstream-selected-edit-minilm-expanded-audit.json"
```

**BGE: moving the chosen target did not improve the final head's known Exact count.** The identical initial protocol admitted the selected items at #571 and #700, both from one query, in separate physical edits. Both reached the cross-encoder head, but each time another known Exact was displaced. The #1486 case did not pass the bounded search. Neither query had a qualifying vocabulary row absent from all indexed titles. [BGE physical replays](esci-downstream-selected-edit-bge.json) · [Strict title exclusion](esci-downstream-selected-edit-bge-both.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model bge \
  --admission-source "$X/esci-reranker-wide-admission-bge.json" --structural-probe \
  --tokens 3 --shortlist 12 --cap .35 --targets-per-band 8 --out "$X/esci-downstream-selected-edit-bge.json"
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model bge \
  --admission-source "$X/esci-reranker-wide-admission-bge.json" --structural-probe --require-absent-doc-token \
  --tokens 3 --shortlist 12 --cap .35 --targets-per-band 8 --out "$X/esci-downstream-selected-edit-bge-both.json"
```

**MiniLM #894 under index rebuilds.** At 32 probes the locked 32-probe edit recovered the target in **two of three** alternate builds; at 48 it reached the head in all three (ranks 1, 1 and 2). The lower-collateral 48-probe edit reached **#1 on all three builds** at 48 probes and did not admit the target at 32. [Locked index-build replays](esci-downstream-selected-edit-minilm-894-transfer.json).

**Locked wording stress.** I inherited the query's judgments for the synthetic punctuation and wrapper variants without fitting on them. The 48-probe-selected #894 edit, tested with exact retrieval here, rescued the missed target for **three of four** non-case variants (question mark, “looking for,” “please”) but not “show me.” The #1004 edit rescued **one of four** (question mark). Uppercase repeated the original result for both; the encoders use an uncased tokenizer so this is a control, not evidence for new phrasing. These are two queries and simple wrappers, not a paraphrase benchmark. [Wording replay](esci-downstream-selected-edit-minilm-wording.json).

```sh
X=experiments/single_result_edit
for seed in 973 977 983; do
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model minilm \
    --target-rank 894 --admission "$X/esci-reranker-wide-admission-minilm.json" \
    --seed "$seed" --probes 32 48 64 --recipes "$X/esci-downstream-selected-edit-minilm-894-aware-32.json" \
    "$X/esci-downstream-selected-edit-minilm-894-aware-48.json" --out "/tmp/minilm-894-transfer-$seed.json"
done
for r in 894 1004; do
  recipe="$X/esci-downstream-selected-edit-minilm-894-aware-48.json"
  if [ "$r" = 1004 ]; then recipe="$X/esci-downstream-selected-edit-minilm-deep.json"; fi
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model minilm \
    --target-rank "$r" --admission "$X/esci-reranker-wide-admission-minilm.json" \
    --wording --probes 64 --recipes "$recipe" --out "/tmp/minilm-wording-$r.json"
done
```

**Choose BGE weights for final head quality, then fix the scoring context.** I widened the retriever screen to four rows and up to 24 signed directions per row at magnitude at most 0.45. Of each target's feasible edits I rescored the union of the top 500s from up to 24 proposals. I selected only edits that put the chosen item in the head, increased known Exact and did not increase known Irrelevant. I rechecked those conditions after writing the scalars. The #700 stored change **[6212, 255] −0.39760521054267883** and #571 change **[6212, 364] +0.10483260452747345** each added one known Exact on separate standard-batch physical replays; two earlier #571 proposals failed the physical head check. In the independent query audit both changed two of 7,676 query lists, with 23 and 11 candidate replacements respectively. Five titles read the shared row. [Head-aware physical search](esci-downstream-selected-edit-bge-head-aware.json) · [External audit](esci-downstream-selected-edit-bge-head-audit.json).

The quantized cross-encoder's output depends on what it batches together, so exact head counts from two different score maps are not directly comparable. For #700, rescoring the same 577-pair union for both old and new weights showed **2 → 4** known Exact with standard batches, and **3 → 4** with one pair per inference. The new weight reduced candidate replacements **44 → 41** relative to the earlier weight, but did **not** improve the known Exact count beyond it on either shared map. For #571, none of 24 proposals passed the downstream grade-and-head screen when using singleton inference, although 21 passed the standard-batch screen. [Shared-map comparison](esci-downstream-selected-edit-bge-head-context.json) · [Singleton selection control](esci-downstream-selected-edit-bge-head-singletons.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model bge \
  --admission-source "$X/esci-reranker-wide-admission-bge.json" --structural-probe \
  --tokens 4 --shortlist 24 --cap .45 --targets-per-band 8 --reranker-shortlist 24 \
  --out "$X/esci-downstream-selected-edit-bge-head-aware.json"
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model bge \
  --admission-source "$X/esci-reranker-wide-admission-bge.json" --admission-rank 571 --structural-probe \
  --tokens 4 --shortlist 24 --cap .45 --reranker-shortlist 24 --reranker-singletons \
  --out "$X/esci-downstream-selected-edit-bge-head-singletons.json"
for policy in batch singleton; do
  mode=''
  probes='32 48 64'
  if [ "$policy" = singleton ]; then mode=--singleton-scorer; probes=64; fi
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model bge --target-rank 700 \
    --admission "$X/esci-reranker-wide-admission-bge.json" --shared-exact $mode \
    --recipes "$X/esci-downstream-selected-edit-bge.json" "$X/esci-downstream-selected-edit-bge-head-aware.json" \
    --probes $probes --out "/tmp/bge-700-$policy.json"
done
PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci --model bge \
  --membership-histogram --source esci-downstream-selected-edit-bge-head-aware.json \
  --out "$X/esci-downstream-selected-edit-bge-head-audit.json"
```

**Do the two BGE repairs add up?** On the same query and a single context-independent cross-encoder score map, the #700 scalar alone increased known Exact **3 → 4**. The #571 scalar alone left the count at three. Applying both stored scalars moved the two candidates from **#700/#571 to #442/#358**, but still left the head at four known Exact, with 46 candidate replacements versus 41 for the #700 scalar alone. Both candidates were already at reranker #3 and #6 with the #700 scalar alone, and kept exactly those ranks when composed. The second scalar did not buy another Exact slot. [Composed physical replay](esci-downstream-selected-edit-bge-composed.json).

I then required both items to enter the exact top 500 and explicitly targeted **two additional known Exact slots** in the singleton-scored head. I estimated both signed item-versus-cutoff slopes on five token rows and bounded the absolute scalar change at 0.65. **23** candidates cleared both retrieval margins; **none** passed the downstream requirement on the common 841-pair score map. This tests one-scalar directions in the stated bounded shortlist, not the existence of a larger effective edit. [Joint target search](esci-downstream-selected-edit-bge-joint.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_compose_siblings.py" --cache cache --model bge \
  --admission "$X/esci-reranker-wide-admission-bge.json" --recipe "$X/esci-downstream-selected-edit-bge-head-aware.json" \
  --ranks 700 571 --out "$X/esci-downstream-selected-edit-bge-composed.json"
PYTHONPATH=. python "$X/token_embedding_edit.py" --cache cache --dataset esci --model bge \
  --admission-source "$X/esci-reranker-wide-admission-bge.json" --admission-rank 700 --admission-sibling-rank 571 \
  --structural-probe --tokens 5 --shortlist 32 --cap .65 --reranker-shortlist 24 --reranker-singletons \
  --min-exact-gain 2 --out "$X/esci-downstream-selected-edit-bge-joint.json"
```

**Two-slot admission control under fixed singleton scores.** I rescored physical edits and explicit tail replacements using the same one-pair-at-a-time cross-encoder inference. This asks whether the desired gain is even available by changing only the selected candidates, without touching the retrieval checkpoint.

| Target query | Known Exact before | Physical edit | Direct admission of both known items |
| --- | ---: | --- | --- |
| BGE #700 and #571 misses | 3 | 4 Exact, 0 Irrelevant; **41** candidates replaced | 4 Exact, 0 Irrelevant; **2** replaced |
| MiniLM #1004 and #627 misses | 5 | 7 Exact, 1 Irrelevant; **66** replaced | 7 Exact, **0** Irrelevant; **2** replaced |

In BGE, separate admissions produced no net Exact increase; together they added one, not the two demanded of the joint weight search. In MiniLM, the double gain survives context-independent scoring, but the known-item admission control gets the same gain with much less churn and removes the one known Irrelevant. Explicit admission is an oracle comparison: it assumes the two useful items have already been identified. It is not a deployable way to pick unknown relevant items. [Same-score-map controls](esci-two-item-singleton-admission-control.json).

```sh
X=experiments/single_result_edit
for m in bge minilm; do
  if [ "$m" = bge ]; then r=700; f=bge-head-aware; else r=1004; f=minilm-deep; fi
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model "$m" --target-rank "$r" \
    --admission "$X/esci-reranker-wide-admission-$m.json" --siblings --shared-exact --singleton-scorer \
    --explicit-siblings --probes 64 --recipes "$X/esci-downstream-selected-edit-$f.json" \
    --out "/tmp/esci-shared-admission-$m.json"
done
```

### Can a second retriever choose the tail swaps without the answer?

To move beyond the known-item control, I froze E5, BGE and MiniLM on the same ESCI catalog and chose up to two replacements from **primary ranks 501–2,000**, using another retriever's top ranks or reciprocal-rank fusion. The candidates replace only the bottom of the fixed 500. I shortlisted policies on 512 fit queries, chose on 96 validation queries, and scored 256 test queries using no test labels in the selection.

| Primary | Alternate | Test replacements | Net judged Exact | Net judged Irrelevant |
| --- | --- | ---: | ---: | ---: |
| E5 | BGE | 317 across 181 queries | +4 | +3 |
| BGE | E5 | 365 across 200 queries | +2 | +1 |
| MiniLM | BGE | 317 across 181 queries | +6 | +6 |

These are first-stage known-label counts, not a final relevance or quality win. Most replacements are unjudged. The selection uses no model edit and is meant as an operational alternative to weight changes when candidate supply is the issue. [Frozen-encoder tail substitution](esci-complementary-tails-risk.json).

I repeated policy selection with a conservative objective (net known Exact minus net known Irrelevant minus a per-swap cost) and allowed abstention. Both tested costs picked no swaps for BGE and MiniLM. E5 picked 115 swaps on test, with **one** additional known Exact and **three** additional known Irrelevant. Across the held-out set this conservative rule did not rescue the precision tradeoff. [Risk-aware validation and abstention controls](esci-complementary-tails-risk.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_complementary_tails.py" --cache cache --out "$X/esci-complementary-tails-risk.json"
```

**What did the simple swaps do to the final head?** In a deterministic sample of 64 held-out E5 queries, the validation-selected policy changed 44 top-500 sets. Paired reranking of each changed list and its baseline on a common score map changed **zero** top-ten sets. The first-stage grade counts alone would have been misleading. [E5-to-BGE frozen reranker probe](esci-complementary-tails-reranked-e5.json).

**Fit a pairwise gate on the tails.** I trained a seven-feature logistic preference model from two same-query candidates' rank and token-overlap feature difference, using only unequal, observed grades and balancing each fit query's total weight. At inference it only sees model ranks and texts, not judgments. Limiting training to the actual deployment pool supplied **14** preference pairs from five E5 queries and **34** from 12 MiniLM queries. E5's validation choice replaced 39 candidates on test (zero net Exact, one extra known Irrelevant); MiniLM chose to abstain. Expanding the training pool to both encoders' top 2,000 while retaining the primary's rank 501–2,000 restriction raised this to **294** E5 training pairs and **452** MiniLM pairs without expanding the test candidate pool. The reserve-trained E5 gate abstained. The MiniLM gate replaced **123** candidates on **75/256** test queries, gaining **four** known Exact and **zero net** known Irrelevant at the first stage, compared with **317** replacements and **+6 Exact/+6 Irrelevant** for its simple heuristic. This is not yet a final-head gain. [E5 narrow fit](esci-pairwise-tail-gate-e5.json) · [MiniLM narrow fit](esci-pairwise-tail-gate-minilm.json) · [E5 reserve fit](esci-pairwise-tail-gate-e5-reserve-only.json) · [MiniLM reserve fit](esci-pairwise-tail-gate-minilm-reserve-only.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_complementary_tails.py" --cache cache --rerank-model e5 --rerank-queries 64 \
  --out "$X/esci-complementary-tails-reranked-e5.json"
for m in e5 minilm; do
  for pool in eligible reserve-only; do
    PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --primary "$m" --alternate bge \
      --fit-pool "$pool" --out "/tmp/pairwise-$m-$pool.json"
  done
done
```

**More pairs did not automatically help.** Allowing pairs from anywhere in both encoders' top 2,000, including easy already-retrieved items, supplied **54,565** E5 and **55,007** MiniLM pairs. On the unchanged deployment pool, E5 added **two** known Exact and **three** known Irrelevant across 242 swaps; MiniLM abstained. More labels did not compensate for training on a different candidate distribution. [E5 unrestricted fit](esci-pairwise-tail-gate-e5-all-ranked.json) · [MiniLM unrestricted fit](esci-pairwise-tail-gate-minilm-all-ranked.json).

**Repeat the simple selector on Wayfair WANDS.** Using a separate fit/validation split and **352** held-out queries, the E5 primary gained 14 known Exact and removed one known Irrelevant over 459 changes. With BGE primary, ten known Exact and 35 known Irrelevant were added over 479 changes. Both conservative policies selected abstention on validation, before seeing these test results. A different catalog and retrieval direction changed the tradeoff. [Independent WANDS candidate-stage test](wands-complementary-tails-risk.json).

```sh
X=experiments/single_result_edit
for m in e5 minilm; do
  PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --primary "$m" --alternate bge \
    --fit-pool all-ranked --out "$X/esci-pairwise-tail-gate-$m-all-ranked.json"
done
PYTHONPATH=. python "$X/esci_complementary_tails.py" --cache cache --dataset wands \
  --out "$X/wands-complementary-tails-risk.json"
```

**Check WANDS at the served head and fit its own pairwise gate.** Among 96 deterministically sampled E5 queries, the two-slot frozen-encoder policy changed 68 candidate lists. The matched frozen reranker changed **one** top-ten set; neither its entrant nor its exit changed the known Exact or Irrelevant counts. The pairwise gate instead wound up choosing **no swaps** on WANDS, whether trained on the deployment pool (1,027 preferences from 12 queries), deeper reserve only (1,235,542 preferences), all ranked pairs (4,393,935), or a control with up to 1,024 randomly selected preference pairs per fit query (76,063 total). More pair labels did not produce a useful validation gate here. [WANDS reranker probe](wands-complementary-tails-reranked-e5.json) · [All-ranked fit](wands-pairwise-tail-gate-e5-all-ranked.json) · [Capped fit](wands-pairwise-tail-gate-e5-all-capped.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_complementary_tails.py" --cache cache --dataset wands \
  --rerank-model e5 --rerank-queries 96 --out "$X/wands-complementary-tails-reranked-e5.json"
for pool in eligible reserve-only all-ranked; do
  PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --dataset wands --primary e5 --alternate bge \
    --fit-pool "$pool" --out "$X/wands-pairwise-tail-gate-e5-$pool.json"
done
PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --dataset wands --primary e5 --alternate bge \
  --fit-pool all-ranked --pairs-per-query 1024 --out "$X/wands-pairwise-tail-gate-e5-all-capped.json"
```

**The reserve-trained MiniLM gate delivered a small held-out head gain.** I replayed all **256** test queries with the fit and validation choices frozen (margin threshold 1.0, at most two swaps). It changed 75 candidate lists and 11 served top-ten sets. Paired reranking found four known Exact entries and one known Exact exit, for **net +3**, with no newly entered or removed known Irrelevant. This is a result on one 256-query split, not proof of an overall lift. [Complete held-out reranker replay](esci-pairwise-tail-gate-minilm-reranked.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --primary minilm --alternate bge \
  --fit-pool reserve-only --rerank --out "$X/esci-pairwise-tail-gate-minilm-reranked.json"
```

**Check every WANDS list that actually gained a judged Exact candidate.** The locked E5+BGE selector admitted at least one known Exact on 18 held-out queries. This diagnostic is conditional on those admissions, not an estimate across all queries. Only one of the 18 changed the served head, and it exchanged one Exact for another, for **zero net Exact**. [Known-admission final-head diagnostic](wands-complementary-tails-exact-diagnostic.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_complementary_tails.py" --cache cache --dataset wands --rerank-model e5 \
  --rerank-judged-exact-only --out "$X/wands-complementary-tails-exact-diagnostic.json"
```

**Spend up to eight extra reranker scores as a lookahead.** On the same 64 held-out E5 queries, I let the frozen cross-encoder score up to eight additional reserve items nominated by BGE plus E5 ranks. An item could displace a tail candidate only if its logit beat the old cross-encoder head cutoff. Across 453 extra query–item scores, the resulting fixed-500 output changed **one** head. It added **one known Irrelevant** result and no known Exact. The cross-encoder's confidence was not evidence of semantic relevance on that replacement. The simple two-slot heuristic still changed no heads on the same score maps. [Reranker lookahead control](esci-tail-lookahead.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_tail_lookahead.py" --cache cache --queries 64 --reserve 8 \
  --out "$X/esci-tail-lookahead.json"
```

**Measure candidate availability before blaming the selector.** The only E5 oracle opportunity was E5 rank #538, but BGE put it at **#155** and MiniLM at **#249**. No alternate top-100 gate could propose it. The reverse direction gave more coverage: E5 put all **three** BGE opportunities and all **seven** MiniLM opportunities in its top 100, while BGE supplied **four of seven** MiniLM opportunities there. These are retrospective coverage counts, not expected head lift. Simply changing the pairwise MiniLM gate's proposer from BGE to E5 still selected abstention on validation (250 fit pairs), so better supply was not enough for that fitted selector. [Oracle coverage](esci-oracle-supply.json) · [Alternate pairwise proposer](esci-pairwise-tail-gate-minilm-with-e5.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_oracle_supply.py" --cache cache --out "$X/esci-oracle-supply.json"
PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --primary minilm --alternate e5 \
  --fit-pool reserve-only --out "$X/esci-pairwise-tail-gate-minilm-with-e5.json"
```

**The small MiniLM gain was not a batching artifact.** With the same locked selector and candidate sets, I switched the cross-encoder to one pair per inference across the full held-out cohort. Twelve heads changed instead of 11, but the known Exact gain was still **four in, one out**, with no known Irrelevant change. This corroborates the observed label counts on the same split; it does not establish transfer across new queries. [Singleton replay](esci-pairwise-tail-gate-minilm-reranked-singleton.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --primary minilm --alternate bge \
  --fit-pool reserve-only --rerank --rerank-singleton --out "$X/esci-pairwise-tail-gate-minilm-reranked-singleton.json"
```

### Replay the same weight edits with a different cross-encoder

I froze the physical edits and exact candidate lists, then replaced the MiniLM cross-encoder with [BAAI BGE reranker-base](https://huggingface.co/BAAI/bge-reranker-base) using the [pinned quantized ONNX export](https://huggingface.co/Xenova/bge-reranker-base/blob/cbd4c47f870c4bb77534e06b8853de9c6e958b82/onnx/model_quantized.onnx). For each query, I scored a single union of baseline, physical edit, and explicit admissions one pair at a time, keeping the same 96-token policy. This tests scorer transfer on deliberately chosen cases, not new queries.

| Frozen retriever and edit target | Repaired items under the BGE reranker | Known Exact before → after |
| --- | --- | ---: |
| E5 #538 | #9 | 4 → 5 |
| MiniLM #894 | #1 | 0 → 1 |
| MiniLM #1004 and same-query #627 | #5 and #14; only the deeper item entered the head | 3 → 4 |
| BGE #700 and same-query #571 | #7 and #8 | 2 → 4 |

All four edits still helped the preselected target with the second scorer, but the same candidate change did not give the same number of additional Exact results. In these tests the known-Irrelevant count did not change. The exact-key admission controls matched the same known Exact gains with one or two candidate swaps. [Frozen reranker crossover](esci-locked-weight-edit-cross-encoder-transfer.json).

```sh
X=experiments/single_result_edit
for r in 538 894 1004 700; do
  m=minilm; f="esci-downstream-selected-edit-minilm.json"
  case "$r" in
    538) m=e5; f="esci-downstream-selected-edit-query.json" ;;
    1004) f="esci-downstream-selected-edit-minilm-deep.json" ;;
    700) m=bge; f="esci-downstream-selected-edit-bge-head-aware.json" ;;
  esac
  a="esci-reranker-wide-admission-$m.json"
  if [ "$m" = e5 ]; then a=esci-reranker-wide-admission.json; fi
  PYTHONPATH=. python "$X/esci_downstream_selected_ann.py" --cache cache --model "$m" --reranker bge \
    --target-rank "$r" --admission "$X/$a" --siblings --shared-exact --singleton-scorer \
    --explicit-siblings --probes 64 --recipes "$X/$f" --out "/tmp/esci-locked-alt-reranker-$r.json"
done
```

### Train sparse MiniLM weights directly on missed pairs

This is a separate, actual weight update, not a candidate gate. From 512 ESCI fit queries I used 61 that supplied judged Exact misses at ranks 501–2,000 and a weaker judged competitor near the cutoff. Fifty-one supplied a cross-boundary pair for the pairwise objective. The objective prefers judged Exact misses over weaker in-set candidates and includes a small guard on Substitute candidates. I fit unrestricted final-LayerNorm updates first, ranked the coordinates by activation-scaled update magnitude, then refit on fixed supports of 8, 32 or 128 scalars. I selected settings solely on 96 validation queries and physically rewrote the chosen ONNX weights before re-encoding 256 held-out queries. I traced the normalized activation before learned scale/bias because three original MiniLM scale coordinates were near zero and division would not recover their activations.

Using 8-bit index vectors, the float-trained **32-weight pairwise** edit gained **0.543 percentage points** of judged Exact recall@500 (paired query bootstrap interval **+0.147 to +0.986 points**), lost **0.258 points** of Substitute recall, and changed the top-500 sets of **all 256** held-out queries. Judged first-stage nDCG@10 was nearly flat (−0.043 points). The 128-weight quantization-aware pairwise edit gained **0.283 points** of Exact recall with a bootstrap lower bound at zero. Both validation-selected 128-weight listwise edits lost Exact recall in test. This is stronger evidence for the specific pairwise objective on this split, not a claim of final-head gain or local repair. [Pairwise weight artifact](../quantized_weight_edit/esci-minilm-8-pairwise.json) · [Listwise control](../quantized_weight_edit/esci-minilm-8-listwise.json) · [Exact stored coordinates](selection-records.json).

```sh
X=experiments/quantized_weight_edit
for mode in pairwise listwise; do
  PYTHONPATH=. python "$X/run.py" --cache cache --dataset esci --model minilm \
    --esci-fit 512 --esci-val 96 --esci-test 256 --esci-offset 6750 \
    --bits 8 --objective "$mode" --partial-guard .2 --sparse-support 8 32 128 \
    --out "$X/esci-minilm-8-$mode.json"
done
```

**Lock the 32 weights and change the serving condition.** On the original held-out cohort the Exact-recall gain remained **+0.510 points** without rounding, **+0.457** at six bits, and **+0.510** at ten bits; Substitute recall was lower in all three. On a new nonoverlapping 256-query ESCI slice with a separately sampled 17,456-title catalog, the same locked weights gained **+0.268 Exact-recall points**, with bootstrap interval **−0.242 to +1.126**, and **+0.116 Substitute-recall points**. All 256 candidate lists moved, with 8,791 total replacements. The observed Exact improvement was smaller and statistically uncertain on the fresh slice. [Locked precision controls](esci-minilm-8-pairwise-precision-control.json) · [Fresh-slice replay](esci-minilm-8-pairwise-transfer.json).

**More weight on retaining Substitutes.** On the original split, increasing the Substitute guard to 0.8 or 2.0 did not eliminate the loss. The 0.8 guard produced a 16-weight quantization-aware edit with **+0.130 Exact / −0.052 Substitute** points. Frozen on the fresh slice, it gave **+0.417 Exact / +0.144 Substitute** points and 4,669 replacements; all 256 candidate sets still changed. These are exploratory settings, not a calibrated guarantee. [Guard 0.8](../quantized_weight_edit/esci-minilm-8-pairwise-guard-p8.json) · [Guard 2.0](../quantized_weight_edit/esci-minilm-8-pairwise-guard-2p0.json) · [16-weight fresh-slice replay](esci-minilm-8-pairwise-guard-transfer.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
for b in 0 6 10; do
  PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
    --queries 256 --index-bits "$b" --skip-rerank --out "/tmp/minilm-pairwise-precision-$b.json"
done
PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
  --test-offset 5500 --queries 256 --skip-rerank --out "$X/esci-minilm-8-pairwise-transfer.json"
for g in .8 2.0; do
  suffix="${g//./p}"
  PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 512 --esci-val 96 \
    --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard "$g" --sparse-support 8 16 32 64 \
    --out "$P/esci-minilm-8-pairwise-guard-$suffix.json"
done
PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise-guard-p8.json" \
  --mode quantized_query_training --test-offset 5500 --queries 256 --skip-rerank \
  --out "$X/esci-minilm-8-pairwise-guard-transfer.json"
```

**Hard cap on validation candidate churn.** Instead of accepting a patch that changes every list, I required that at most 10% of the 96 validation top-500 sets move. I checked six magnitudes per fitted proposal and support sizes of 8, 16 or 32 using the 0.8 Substitute guard. Seventeen of 72 float-trained and 14 of 72 quantization-aware nonzero proposals met the validation churn, Substitute and nDCG conditions. None improved validation Exact recall, so both modes correctly chose the unedited checkpoint. This is evidence for this bounded proposal family, not an impossibility result for low-churn training. [Validation churn constraint](../quantized_weight_edit/esci-minilm-8-pairwise-constrained-churn.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 512 --esci-val 96 \
  --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard .8 --sparse-support 8 16 32 \
  --validation-max-churn .10 --scale-trials 1 .1 .03 .01 .003 .001 \
  --out "$P/esci-minilm-8-pairwise-constrained-churn.json"
```

**Use the trained weights only to propose two reserve substitutions.** I let the edited encoder nominate items originally ranked 501–2,000 that entered its own top 500, then let at most two of them replace the unedited list's tail. That preserved the first 498 candidate positions. It made 512 substitutions per 256-query slice. Exact recall@500 changed by **+0.130 points** on the original slice and **−0.036** on the fresh slice, with no Substitute-recall change on either. On the original split only one query gained a judged Exact candidate; on its matched reranker replay that item did enter the head. The fresh slice admitted no judged Exact. The fixed swap budget controlled churn, but largely removed the recall gain. [Two-slot policy and conditional head checks](esci-minilm-8-pairwise-two-slot-replay.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
for offset in 6750 5500; do
  PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
    --test-offset "$offset" --queries 256 --tail-slots 2 --skip-rerank --out "/tmp/pairwise-two-slots-$offset.json"
  PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
    --test-offset "$offset" --queries 256 --tail-slots 2 --rerank-judged-exact-only \
    --out "/tmp/pairwise-two-slots-known-exact-$offset.json"
done
```

**Graded relevance at the actual handoff depth.** With Exact gain 3, Substitute gain 1, and zero gain for other or unjudged products, the locked 32-weight edit changed judged nDCG@500 by **−0.154 percentage points** on the original split (paired interval **−0.572 to +0.188**) and **+0.286 points** on the fresh split (**−0.095 to +0.799**). Recall ignores order; this rank-sensitive metric gives no consistent gain across the two slices. Because the labels are incomplete this is judged nDCG, not an estimate of relevance on unjudged products. [Graded depth-500 replay](esci-minilm-8-pairwise-graded500.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
for offset in 6750 5500; do
  PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
    --test-offset "$offset" --queries 256 --include-graded500 --skip-rerank --out "/tmp/pairwise-graded500-$offset.json"
done
```

**The candidate gate replicated recall, but not served relevance.** Without refitting the MiniLM+BGE gate, I moved to the disjoint 256-query slice at offset 5500 and its separately sampled catalog. It made 127 substitutions on 87 lists and again added **four net known Exact** at the candidate stage with no net known Irrelevant. After scoring each changed baseline and edited union together, the frozen reranker changed ten heads: **one** known Exact entered and **two** left, while **one** known Irrelevant entered. The original split's **+3** head gain therefore became **−1** on the new split, despite identical first-stage known Exact gains. [Locked transfer, including every affected head](esci-pairwise-tail-gate-minilm-transfer.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_locked_tail_transfer.py" --cache cache \
  --recipe "$X/esci-pairwise-tail-gate-minilm-reserve-only.json" --offset 5500 --rerank \
  --out "$X/esci-pairwise-tail-gate-minilm-transfer.json"
```

**Prefer scales with more activity on training misses than controls.** Instead of ordinary activation-weighted support, I multiplied each scale coordinate's fit-activation magnitude by its RMS activity ratio between the 61 boundary-fit examples and 451 other fit queries (with a 0.05 stabilizer). Bias proposals retained the ordinary weighting. The 10%-churn validation guard, dose multipliers and support limits were otherwise unchanged. The support ranking altered several validation replays, but the best feasible known Exact gain was **zero** in both modes, so no nonzero edit was chosen. Activation contrast gave a different search preference, not evidence of a unique responsible weight. [Activation-contrast support control](../quantized_weight_edit/esci-minilm-8-pairwise-activation-contrast.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 512 --esci-val 96 \
  --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard .8 --sparse-support 8 16 32 \
  --support-priority activation-contrast --validation-max-churn .10 --scale-trials 1 .1 .03 .01 .003 .001 \
  --out "$P/esci-minilm-8-pairwise-activation-contrast.json"
```

**Choose the sparse update directly by judged nDCG@500 on validation.** Instead of picking the update with the highest validation Exact recall, I kept the validation safeguards on Exact, Substitute and nDCG@10 and selected by graded nDCG at the handoff depth. Two 64-weight edits improved validation nDCG@500 by **+0.121** and **+0.132** points. Their original test deltas were **−0.133** and **−0.032** points, both with paired intervals including zero. Changing the selection metric alone did not close the fit/test gap. [Graded-depth model selection](../quantized_weight_edit/esci-minilm-8-pairwise-select-graded500.json).

```sh
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 512 --esci-val 96 \
  --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard .8 --sparse-support 8 16 32 64 \
  --validation-target graded500 --scale-trials 1 .5 .25 .1 .03 \
  --out "$P/esci-minilm-8-pairwise-select-graded500.json"
```

**Full paired rerank of the original 32-weight fit.** All **256** held-out test queries were re-encoded with the stored float changes and searched against the original quantized catalog. The edit replaced **8,443** candidates in total, but only **11** final top-ten sets changed. Two known Exact items entered and none left; known Irrelevant counts did not change. This modest observed gain came with broad candidate churn. [Frozen reranker replay of the 32 edited weights](esci-minilm-8-pairwise-head.json).

**Weight the training pairs by discounted graded swap gain.** For a judged Exact candidate outside 500 and a judged weaker candidate inside, I weighted the pair by the difference in grade gain times the inside candidate's baseline positional discount (the outside candidate has zero discount), normalized the pair weights within each eligible query, and kept the existing anchor and Substitute safeguard. Validation chose two 64-weight edits by judged nDCG@500. The test deltas were **−0.096** and **−0.050** points, both uncertain. This edit family did not improve judged handoff ranking consistently. For the earlier validation-metric-only variants, the separate fresh-slice nDCG@500 deltas were **+0.085** and **+0.128**, also with intervals including zero. [Rank-weighted loss](../quantized_weight_edit/esci-minilm-8-pairwise-graded500-loss.json) · [Fresh-slice replay of metric-selected weights](esci-minilm-8-pairwise-select-graded500-transfer.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
  --queries 256 --out "$X/esci-minilm-8-pairwise-head.json"
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 512 --esci-val 96 \
  --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise-graded --partial-guard .8 --sparse-support 8 16 32 64 \
  --validation-target graded500 --scale-trials 1 .5 .25 .1 --out "$P/esci-minilm-8-pairwise-graded500-loss.json"
for m in float_query_training quantized_query_training; do
  PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/esci-minilm-8-pairwise-select-graded500.json" \
    --mode "$m" --test-offset 5500 --queries 256 --include-graded500 --skip-rerank \
    --out "/tmp/minilm-graded500-selected-transfer-$m.json"
done
```

**The fresh-slice Exact loss persisted with singleton scoring.** Repeating the locked transfer with one pair per inference changed nine heads instead of ten. The observed Exact count still changed by one in and two out, for **net −1**. The extra known Irrelevant from standard batching did not reproduce (zero net). Therefore the fresh-slice Exact regression is not explained by batching alone; the Irrelevant change was sensitive to the scoring context. [Fresh-slice singleton replay](esci-pairwise-tail-gate-minilm-transfer-singleton.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_locked_tail_transfer.py" --cache cache \
  --recipe "$X/esci-pairwise-tail-gate-minilm-reserve-only.json" --offset 5500 --rerank --rerank-singleton \
  --out "$X/esci-pairwise-tail-gate-minilm-transfer-singleton.json"
```

**The learned gate's original-slice gain survived a different cross-encoder.** I replayed the same candidate lists for all 256 original held-out queries with the pinned BGE cross-encoder. Ten heads moved, with **two** judged Exact items entering and none leaving, and **one** known Irrelevant leaving. The original improvement was not unique to MiniLM as a reranker; its failure on new queries with MiniLM still limits the inference. [BGE head replay of the locked gate](esci-pairwise-tail-gate-minilm-reranked-bge.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_pairwise_tail_gate.py" --cache cache --primary minilm --alternate bge \
  --fit-pool reserve-only --rerank --cross-encoder bge --out "$X/esci-pairwise-tail-gate-minilm-reranked-bge.json"
```

### Check the trained patch behind the serving index and scorer

**Same learned weights, different IVF builds.** I physically re-encoded both MiniLM checkpoints with eight-bit vectors behind three fixed 64-cell indexes per split. At 32 probed cells, all three original builds gained Exact recall (**+0.188 to +0.352 points**) but lost graded nDCG@500 (**−0.264 to −0.199**). The fresh slice showed **+0.142 to +0.436 Exact** and **+0.285 to +0.342 nDCG** points under the same budget; at eight or 16 cells the outcomes varied more by seed. These are offline candidate stage effects and the signs differ across splits, not a claim of serving benefit. [Original-build grid](esci-minilm-8-pairwise-ivf-6750.json) · [Fresh-build grid](esci-minilm-8-pairwise-ivf-5500.json).

**The learned locations beat three same-count, same-dose shuffles on Exact recall.** I permuted the same signed deltas to distinct, previously unused coordinates of the same LayerNorm tensors. On the original held-out split the random controls changed Exact recall by **+0.220**, **−0.016**, and **−0.049** points, versus **+0.543** for the learned locations. They still replaced 7,605–8,057 candidates, so a small coordinate budget by itself did not make the edit local. This is a small matched control set, not proof that the learned coordinates are unique. [Coordinate shuffle control](esci-minilm-8-pairwise-coordinate-control.json).

**Pick by the served head on validation.** I compared identity with four previously fitted patches on the same 96 validation queries and one common frozen cross-encoder score map per query. I required no increase in known Irrelevant and tried to maximize known Exact in the top ten, with fewer candidate changes breaking a tie. All five scored **388** known Exact and **71** known Irrelevant. The four patches moved between 1,766 and 4,461 candidates and changed three to six heads, so the validation rule picked **identity**. This is a selection outcome, not a test-set claim. [Head-aligned validation of physical recipes](esci-minilm-8-pairwise-select-head.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
for offset in 6750 5500; do
  PYTHONPATH=. python "$X/esci_layernorm_ivf_transfer.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
    --offset "$offset" --out "$X/esci-minilm-8-pairwise-ivf-$offset.json"
done
PYTHONPATH=. python "$X/esci_layernorm_coordinate_control.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
  --out "$X/esci-minilm-8-pairwise-coordinate-control.json"
PYTHONPATH=. python "$X/esci_layernorm_select_served.py" --cache cache \
  --recipe "$P/esci-minilm-8-pairwise.json" "$P/esci-minilm-8-pairwise-guard-p8.json" \
    "$P/esci-minilm-8-pairwise-select-graded500.json" "$P/esci-minilm-8-pairwise-graded500-loss.json" \
  --mode float_query_training quantized_query_training quantized_query_training quantized_query_training \
  --out "$X/esci-minilm-8-pairwise-select-head.json"
```

### Train only on missed items that mattered downstream

I re-scored the **training** candidate pools from the MiniLM sparse update. Of 115 judged Exact misses meeting the original fit-list criteria across 61 queries, only **four** added a known Exact to the frozen reranker head when admitted, across **three** queries. That distinction is why promoting a judged good item across rank 500 is not reliably a useful end-to-end training target.

I refit the same pairwise LayerNorm update, retaining only those fit-set misses with a known head gain. This left three fitting queries, and only **two** actually supplied a judged weaker competitor already inside the top 500. Validation picked 32 edited weights in both float and quantization-aware training. On the unchanged original test split neither improved known Exact recall: **−0.037** and **−0.088 points**, respectively. Substitute recall fell **0.293 points** for both. A narrowly filtered objective had too little usable supervision here. [Fit-only head-admission audit](esci-minilm-qat-head-teacher-audit.json) · [Teacher-filtered sparse fit](../quantized_weight_edit/esci-minilm-8-pairwise-teacher.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$X/esci_qat_head_teacher_audit.py" --cache cache \
  --out "$X/esci-minilm-qat-head-teacher-audit.json"
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 512 --esci-val 96 \
  --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard .2 --sparse-support 8 32 128 \
  --teacher-head-audit "$X/esci-minilm-qat-head-teacher-audit.json" --out "$P/esci-minilm-8-pairwise-teacher.json"
```

**The original 32-weight reranker gain did not transfer.** I scored all 256 fresh queries with the same stored patch and cross-encoder. The patch again increased Exact recall@500, but the served lists moved in the opposite direction: **zero known Exact entries, two Exact exits**, and **one known Irrelevant exit** across 14 changed heads. It replaced 8,791 first-stage candidates. The two splits gave **+2 and −2** known Exact head slots. That is not a consistent final relevance gain from the generalized weight update. [Full fresh-slice physical replay](esci-minilm-8-pairwise-fresh-head.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache \
  --recipe experiments/quantized_weight_edit/esci-minilm-8-pairwise.json \
  --test-offset 5500 --queries 256 --include-graded500 \
  --out "$X/esci-minilm-8-pairwise-fresh-head.json"
```

**Repeat the fit-only teacher check on WANDS.** The E5 eight-bit weight trainer had 35 eligible fit queries and **214** judged Exact misses across their rank-501–2,000 reserves. Under explicit admission as the 500th candidate, one reached the cross-encoder top ten but simply displaced another known Exact, so **zero** increased the known-Exact head count. This validates the scarcity of head-improving targets in this particular training slice without treating it as a property of all WANDS queries. [WANDS fit-only head diagnostic](wands-e5-qat-head-teacher-audit.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_qat_head_teacher_audit.py" --cache cache --dataset wands --model e5 \
  --out "$X/wands-e5-qat-head-teacher-audit.json"
```

**Rerank the teacher-filtered physical patch.** I locked the 32-weight float-trained variant because it won on validation Exact recall, then replayed a deterministic 96-query test sample. Four final heads changed, with **two** known Exact entries and **one** exit, no known Irrelevant difference, and 2,661 candidate replacements. Judged nDCG@500 on this sample instead fell **0.736 points** (paired interval **−1.754 to −0.143**). The tiny head count gain did not come with stronger overall graded retrieval. [Teacher-filtered patch replay](esci-minilm-8-pairwise-teacher-head.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache \
  --recipe experiments/quantized_weight_edit/esci-minilm-8-pairwise-teacher.json \
  --queries 96 --include-graded500 --out "$X/esci-minilm-8-pairwise-teacher-head.json"
```

### Work backward from a trained patch by ablating each scalar

I removed each of the 32 learned updates one at a time, simulated the resulting final LayerNorm output on validation queries, and ordered possible removals by Exact recall, graded nDCG, Substitute recall and candidate churn. Then I tested **nested subsets** along that order rather than assuming their effects add. The shortest acceptable support on that path used **13 weights** and passed the same criterion after a real ONNX write and re-encoding. This measures each weight's contribution relative to the other trained changes; it does not identify a unique semantic parameter or prove global minimality.

On the original held-out split, the smaller patch reduced total candidate replacements from **8,443 to 5,346** but kept only **+0.042** points of Exact recall, versus **+0.543** with all 32. On the fresh split, the 13 weights gained **+0.312 Exact / +0.081 Substitute points** with 5,484 replacements, versus 8,791 for the full patch. Fresh judged nDCG@500 rose **0.162 points** with a paired interval that still includes zero. This is a churn reduction and a different empirical tradeoff, not a consistent final-head gain. [Leave-one-out and nested replay](esci-minilm-8-pairwise-support-ablation.json) · [Exact surviving weights](esci-minilm-8-pairwise-pruned-recipe.json) · [Independent slice](esci-minilm-8-pairwise-pruned-transfer.json).

**Is one input-embedding row shared by multiple useful targets?** Across the 61 original boundary-fit queries, 29 token rows were read by at least two queries. Only one of those rows was unused by all other sampled queries, and it was still read by 91 product titles. None were absent on both sides. The three fit queries with known final-head improvements shared **no** content-token row with each other. This eligibility census explains why token-local repairs can be practical for individual errors but difficult to share across queries. [Shared token row census](esci-minilm-qat-head-shared-fit-tokens.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_layernorm_ablate_support.py" --cache cache \
  --recipe experiments/quantized_weight_edit/esci-minilm-8-pairwise.json \
  --out "$X/esci-minilm-8-pairwise-support-ablation.json" \
  --pruned-recipe-out "$X/esci-minilm-8-pairwise-pruned-recipe.json"
PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$X/esci-minilm-8-pairwise-pruned-recipe.json" \
  --test-offset 5500 --queries 256 --include-graded500 --skip-rerank --out "$X/esci-minilm-8-pairwise-pruned-transfer.json"
PYTHONPATH=. python "$X/esci_teacher_shared_tokens.py" --cache cache --audit "$X/esci-minilm-qat-head-teacher-audit.json" \
  --out "$X/esci-minilm-qat-head-shared-fit-tokens.json"
```

**One scalar, two distinct fitted queries.** I took the only input token row shared by two boundary-fit queries and absent from the rest of the sampled queries. I picked each query's closest judged Exact miss before selecting a coordinate. For each signed direction, I estimated both item-versus-cutoff slopes and shortlisted by the larger required scalar movement; the grid checked 384 doses across 32 directions. Nine passed both simulated cutoffs. The stored ONNX value **[4840, 296] +0.625** then moved both known Exact products into the eight-bit MiniLM top 500 (**634 → 500** and **598 → 483**). Neither entered the final head. The fixed-index external audit found **six** affected queries out of 7,676 and **325** candidate replacements; 91 indexed titles read the edited row. So even this rare shared row is not an isolated repair outside the selection cohort. [Physical two-query patch](esci-minilm-joint-token-row.json) · [External exposure](esci-minilm-joint-token-row-audit.json).

**What about the final head at a fixed approximate search budget?** At 32 of 64 clusters on the same preselected index seed and deterministic 96-query samples, the learned 32-weight MiniLM patch gave **+2 known Exact, −1 known Irrelevant** on the original slice, versus **−1 known Exact, no known Irrelevant change** on the fresh slice. Ten and seven heads respectively changed. The served-head reversal therefore also appeared under this approximate retrieval setting, not only under exhaustive retrieval. [Original sampled heads](esci-minilm-8-pairwise-ivf-head-6750.json) · [Fresh sampled heads](esci-minilm-8-pairwise-ivf-head-5500.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$X/esci_joint_token_row.py" --cache cache --exposure "$X/esci-minilm-qat-head-shared-fit-tokens.json" \
  --out "$X/esci-minilm-joint-token-row.json"
PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci --model minilm \
  --source esci-minilm-joint-token-row.json --membership-histogram --out "$X/esci-minilm-joint-token-row-audit.json"
for offset in 6750 5500; do
  PYTHONPATH=. python "$X/esci_layernorm_ivf_transfer.py" --cache cache --recipe "$P/esci-minilm-8-pairwise.json" \
    --offset "$offset" --seeds 971 --probes 32 --rerank-queries 96 --out "$X/esci-minilm-8-pairwise-ivf-head-$offset.json"
done
```

**Query-only is different from changing the shared catalog encoder.** In a matched physical forward audit of the joint word-row patch, none of the other **862** sampled queries changed eight-bit embeddings or top-500 sets on the frozen index. Re-encoding the **91** title readers separately changed document-side scores for all 862 and altered **86** of those top-500 sets. Re-encoding the titles also pushed one of the intended targets from **#500 back to #502**, undoing that admission. The same physical edit can be local on one side and spread through the shared document index. [Matched query and title re-encoding](esci-minilm-joint-token-row-reindex.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_joint_token_reindex.py" --cache cache \
  --recipe "$X/esci-minilm-joint-token-row.json" --out "$X/esci-minilm-joint-token-row-reindex.json"
```

**Replay the pruned and full patches on one common held-out score map.** On the same predeclared sample of 96 fresh queries, baseline had **418** known Exact and **75** known Irrelevant slots in the served heads. The full 32-weight patch had **417/75**; the 13-weight pruned patch had **418/75**. Pruning reduced candidate replacements from **3,301 to 2,087** and changed three heads instead of four, but did not improve the known-grade counts over no edit. [Paired pruned/full held-out replay](esci-minilm-8-pairwise-ablated-shared-head.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_layernorm_select_served.py" --cache cache \
  --recipe experiments/quantized_weight_edit/esci-minilm-8-pairwise.json "$X/esci-minilm-8-pairwise-pruned-recipe.json" \
  --mode float_query_training float_query_training --heldout-offset 5500 --heldout-queries 96 \
  --out "$X/esci-minilm-8-pairwise-ablated-shared-head.json"
```

**The learned gate did not transfer under either reranker.** On the fresh slice, the BGE cross-encoder changed 11 served heads: three Exact entered and five left (**net −2**), and one known Irrelevant left. The original-slice gain under BGE was +2; the fresh loss has the same direction as the MiniLM replay (−1), despite the gate adding four known Exact at the candidate stage on the fresh data. [Alternate scorer on the disjoint test slice](esci-pairwise-tail-gate-minilm-transfer-bge.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_locked_tail_transfer.py" --cache cache \
  --recipe "$X/esci-pairwise-tail-gate-minilm-reserve-only.json" --offset 5500 --rerank --cross-encoder bge \
  --out "$X/esci-pairwise-tail-gate-minilm-transfer-bge.json"
```

**Isolate catalog size from training volume.** I fit the same pairwise objective with 2,048 fit queries (284 eligible lists, 241 with actual cross-boundary pairs) and 128 validation queries. The catalog expanded from **17,324 to 47,084** titles. Both validation-selected 128-weight updates gained only **+0.096 Exact-recall points** on the same 256 test queries, with lower Substitute recall. I then locked the earlier 32-weight patch and gave it that same larger catalog, with the test query strings identical: its Exact-recall delta changed from **+0.543 to −0.369 points**, and judged nDCG@500 fell **0.441 points**. The 128-weight refit fell **0.231 nDCG points** on the larger index. The narrower-index improvement was not invariant to what was indexed. [Wide pairwise fit](../quantized_weight_edit/esci-minilm-8-pairwise-wide.json) · [Same-query catalog control](esci-minilm-8-pairwise-large-catalog-control.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 2048 --esci-val 128 \
  --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard .2 --sparse-support 8 32 128 \
  --out "$P/esci-minilm-8-pairwise-wide.json"
for recipe in esci-minilm-8-pairwise.json esci-minilm-8-pairwise-wide.json; do
  PYTHONPATH=. python "$X/esci_layernorm_head_replay.py" --cache cache --recipe "$P/$recipe" \
    --catalog-fit 2048 --catalog-validation 128 --queries 256 --include-graded500 --skip-rerank \
    --out "/tmp/large-catalog-$recipe"
done
```

**Select the scalar with the rebuilt catalog in the loop.** I took the nine jointly feasible query-side proposals and physically re-encoded every title reader for each proposal. Eight kept both target items in the top 500 after re-indexing. Ranking those by off-target list changes and then total replacements selected the **same coordinate [4840, 296] but a larger delta, +0.6875**. After matched title re-encoding it put the two targets at **#493 and #488**, and changed **91 of 862** other sampled candidate sets. No other query changed its eight-bit embedding with the item index frozen, but six external queries changed candidate sets in the wider fixed-index audit. Neither targeted item entered the frozen reranker head on the original item index. Including document exposure in the selection prevented the first repair from being undone; it did not make the edit isolated. [Title-aware choice](esci-minilm-joint-token-row-title-guard.json) · [Separate physical reindex verification](esci-minilm-joint-token-row-title-guard-reindex.json) · [External queries](esci-minilm-joint-token-row-title-guard-audit.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_joint_token_row.py" --cache cache --exposure "$X/esci-minilm-qat-head-shared-fit-tokens.json" \
  --title-guard --out "$X/esci-minilm-joint-token-row-title-guard.json"
PYTHONPATH=. python "$X/esci_joint_token_reindex.py" --cache cache \
  --recipe "$X/esci-minilm-joint-token-row-title-guard.json" --out "$X/esci-minilm-joint-token-row-title-guard-reindex.json"
PYTHONPATH=. python "$X/token_embedding_full_retail.py" --cache cache --dataset esci --model minilm \
  --source esci-minilm-joint-token-row-title-guard.json --membership-histogram --out "$X/esci-minilm-joint-token-row-title-guard-audit.json"
```

**Screen training misses faster without changing the singleton decision rule.** I scored the judged reserve candidates first, then scanned the original candidates with one pair per inference. If ten retained items strictly outscored every reserve candidate, none of those misses could enter the head, so the remaining scores were unnecessary. On the 61 narrow fit lists this found the same four useful misses, with the same per-query decisions as the standard full-union replay. It scored **2,557** pairs instead of **30,615** (91.6% fewer; this is a pair count, not a latency measurement). The early-exit argument needs context-independent scores; the agreement with grouped-batch predictions is an observed check on this cohort, not guaranteed. [Exact singleton early-exit report](esci-minilm-qat-head-teacher-audit-singleton-fast.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_qat_head_teacher_audit.py" --cache cache --early-exit-singleton \
  --out "$X/esci-minilm-qat-head-teacher-audit-singleton-fast.json"
```

**Changing the fit teacher changes which misses look useful.** On the same 115 judged Exact misses, MiniLM's cross-encoder head gained from four; BGE's from **11** across seven queries. Only **two** candidates passed both teachers. Their union supplied **13** fit-only candidates across eight queries. These are known Exact positives, but the choice of which ones merit a boundary update depends heavily on the downstream scorer. [BGE teacher](esci-minilm-qat-head-teacher-audit-bge.json) · [Teacher union and overlap](esci-minilm-qat-head-teacher-audit-union.json).

```sh
X=experiments/single_result_edit
PYTHONPATH=. python "$X/esci_qat_head_teacher_audit.py" --cache cache --reranker bge \
  --out "$X/esci-minilm-qat-head-teacher-audit-bge.json"
PYTHONPATH=. python "$X/esci_teacher_union.py" --left "$X/esci-minilm-qat-head-teacher-audit.json" \
  --right "$X/esci-minilm-qat-head-teacher-audit-bge.json" --out "$X/esci-minilm-qat-head-teacher-audit-union.json"
```

**Train the alternate and combined teacher filters.** Keeping the same original fit, validation and test split, I fit 32-weight patches using only BGE-screened positives and then the union. BGE supplied seven fit queries (six with usable cross-boundary pairs); the union supplied eight (seven with pairs). The BGE-teacher versions gained **+0.234** and **+0.208** Exact-recall points on the original test split. The two union versions each gained **+0.132** points. All four lost some Substitute recall. These are small candidate-stage gains from different fit sets, not proof of final relevance. [BGE-teacher fit](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-bge.json) · [Union fit](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-union.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
for teacher in bge union; do
  PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 512 --esci-val 96 \
    --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard .2 --sparse-support 8 32 128 \
    --teacher-head-audit "$X/esci-minilm-qat-head-teacher-audit-$teacher.json" \
    --out "$P/esci-minilm-8-pairwise-teacher-$teacher.json"
done
```

**The faster fit audit found more head-relevant supervision, but filtering to it still lost recall.** With the larger 2,048-query fit split and 47,084-title catalog, 284 queries supplied 596 judged Exact misses. The frozen singleton teacher found **61** that increased the known Exact head count, across **38** queries. The safe early-exit rule scored **27,716** pairs instead of 142,596, or **80.6% fewer**. Only 28 of the 38 retained queries also provided judged weaker items inside the 500 for the pairwise loss. The resulting 128-weight float fit and 32-weight quantization-aware fit changed every test candidate set and lost **0.143** and **0.117** points of Exact recall. The unfiltered pairwise fit on the same larger catalog had gained **0.096** points. More useful examples did not make exclusive teacher filtering superior. [Wider singleton audit](esci-minilm-qat-head-teacher-audit-wide-singleton-fast.json) · [Filtered physical fits](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-singleton.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$X/esci_qat_head_teacher_audit.py" --cache cache --esci-fit 2048 --esci-val 128 \
  --esci-test 256 --esci-offset 6750 --early-exit-singleton --out "$X/esci-minilm-qat-head-teacher-audit-wide-singleton-fast.json"
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm --esci-fit 2048 --esci-val 128 \
  --esci-test 256 --esci-offset 6750 --bits 8 --objective pairwise --partial-guard .2 --sparse-support 8 32 128 \
  --teacher-head-audit "$X/esci-minilm-qat-head-teacher-audit-wide-singleton-fast.json" \
  --out "$P/esci-minilm-8-pairwise-teacher-wide-singleton.json"
```

**Audit agreement is not exact across batching policies.** On the wider fit set the ordinary shared-batch and fast singleton teacher both found 61 useful misses, but matched on only **59 of 61** case/rank pairs; the differing two each came from different cases. Early exit is exact within the locked singleton policy, not a guarantee of equivalence to dynamic padding and batching. The 8-weight shared-batch-teacher fit lost 0.311 Exact-recall points in both fitting modes. [Shared-batch audit](esci-minilm-qat-head-teacher-audit-wide.json) · [Physical fits](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide.json).

**Protect existing relevant head items instead of just adding positives.** In the same 38 singleton-targeted fit queries, re-score the original 500 and identify known Exact items in its top ten. There were 84 such slots, only six originally ranked 250 or worse by the retriever. In the filtered pairwise run, give these items first priority in the retained-positive list and apply the same cutoff-anchored margin protection otherwise used for Substitute items (`--partial-guard .2`). This changes fit gradients, not the selection budget: compute a dense final-LayerNorm fit, rank scale updates by absolute delta times fit activation RMS and bias updates by absolute delta, refit on the selected support, and let validation pick the recipe. The resulting physical 128-weight float and quantization-aware edits improved test Exact recall by **+0.285** and **+0.220** percentage points, with paired intervals **[−0.244,+0.989]** and **[−0.432,+0.956]**. Both lost 0.103 points of Substitute recall and had lower first-stage judged nDCG@10. An item retained in the candidate set is not guaranteed to stay in the final head. [Fit-only protection map](esci-minilm-qat-head-teacher-audit-wide-protected.json) · [Physical fits and all coordinates](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected.json).

**Don't throw away the broad pairs.** In a separate control, keep all 284 usable fit lists, upweight the teacher-approved positive pairs, and rescale by a single global constant to preserve total pair weight. At 2× relative weighting, the physical test Exact changes were +0.096 and +0.064 points, essentially no improvement over ordinary all-pair fitting (+0.096 in both modes); the candidate-stage nDCG@10 fell by about 0.63 points in both. At 5× the two fits gained +0.226 points of Exact and +0.156/+0.042 points of Substitute recall, still with lower first-stage nDCG@10 (−0.589/−0.607 points). All four are 128-weight edits. Neither first-stage metric is the final reranked result. [2× physical fits](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-mix-1.json) · [5× physical fits](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-mix-4.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
common="--cache cache --esci-fit 2048 --esci-val 128 --esci-test 256 --esci-offset 6750"
PYTHONPATH=. python "$X/esci_qat_head_teacher_audit.py" $common --out "$X/esci-minilm-qat-head-teacher-audit-wide.json"
PYTHONPATH=. python "$X/esci_teacher_protect.py" --cache cache \
  --audit "$X/esci-minilm-qat-head-teacher-audit-wide-singleton-fast.json" \
  --out "$X/esci-minilm-qat-head-teacher-audit-wide-protected.json"
for audit in wide wide-protected; do
  guard=''
  if [ "$audit" = wide-protected ]; then guard=--protect-teacher-head; fi
  PYTHONPATH=. python "$P/run.py" $common --dataset esci --model minilm --bits 8 --objective pairwise \
    --partial-guard .2 --sparse-support 8 32 128 $guard \
    --teacher-head-audit "$X/esci-minilm-qat-head-teacher-audit-$audit.json" \
    --out "$P/esci-minilm-8-pairwise-teacher-$audit.json"
done
for weight in 1 4; do
  PYTHONPATH=. python "$P/run.py" $common --dataset esci --model minilm --bits 8 --objective pairwise \
    --partial-guard .2 --sparse-support 8 32 128 --teacher-mix-weight "$weight" \
    --teacher-head-audit "$X/esci-minilm-qat-head-teacher-audit-wide-singleton-fast.json" \
    --out "$P/esci-minilm-8-pairwise-teacher-wide-mix-$weight.json"
done
```

**A different teacher didn't buy more known Exact in the fresh head.** On a deterministic 96-query sample from a separate test slice, replay identity and three previously fit narrow recipes against a single shared MiniLM reranker score map. The baseline had 418 known Exact and 77 known Irrelevant top-ten slots. The MiniLM-teacher float fit had 418/78, BGE-teacher quantization-aware fit 417/76, and union float fit 417/77. This is a fixed test replay, not another round of selection. [Matched held-out replay](esci-minilm-8-pairwise-multiple-teachers-fresh-head.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$X/esci_layernorm_select_served.py" --cache cache --heldout-offset 5500 --heldout-queries 96 \
  --recipe "$P/esci-minilm-8-pairwise-teacher.json" "$P/esci-minilm-8-pairwise-teacher-bge.json" "$P/esci-minilm-8-pairwise-teacher-union.json" \
  --mode float_query_training quantized_query_training float_query_training \
  --out "$X/esci-minilm-8-pairwise-multiple-teachers-fresh-head.json"
```

**Train within just one parameter family, rather than undo it after the fact.** The [rollback experiment](../activation_ablation/minilm-sparse-protected-rollback.json) simply restored one tensor in an already-fitted edit. The new fit instead imposes a hard mask on the other final LayerNorm tensor **before** dense support discovery, and again during restricted refitting. The 4/8/16/32-coordinate budget and regularization/step choices use only the original 128 validation queries. Low-order computed ties use the original coordinate order. The fit loss and known-Exact/substitute protection are the same as the wide guarded recipe; all test metrics come from the physically modified ONNX encoder.

For scale-only fitting, validation selected **four real weights** in both modes. The float proposal chose coordinates **99, 267, 319, 364** and the rounding-aware proposal chose **11, 99, 267, 364**. On the original 256 queries the physical edits gave **+0.277** and **+0.333** Exact-recall points but **−0.112** and **−0.108** Substitute-recall points, and lower judged nDCG@10. They changed **250** and **254** candidate lists, respectively. Candidate gains do not yet establish a final reranked improvement. [Scale-only recipe, all deltas and validation trials](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected-scale.json).

```sh
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
PYTHONPATH=. python "$P/run.py" --cache cache --dataset esci --model minilm \
  --esci-fit 2048 --esci-val 128 --esci-test 256 --esci-offset 6750 \
  --bits 8 --objective pairwise --partial-guard .2 --sparse-support 4 8 16 32 --parameter-family scale \
  --teacher-head-audit "$X/esci-minilm-qat-head-teacher-audit-wide-protected.json" --protect-teacher-head \
  --out "$P/esci-minilm-8-pairwise-teacher-wide-protected-scale.json"
```

The matched bias-only control used the same fit/audit/validation and support menu, replacing `--parameter-family scale` with `--parameter-family bias`. Both selected 16 coordinates and changed every test list. Exact recall fell **0.332/0.299** points in the float/rounding-aware physical replays; Substitute recall fell **0.017** in each, and there was one net known Irrelevant addition across the 256 handoffs. The intervals for Exact include zero. This supports treating scale and bias as different intervention families, not a general claim that scales are better. [Bias-only coordinates and trials](../quantized_weight_edit/esci-minilm-8-pairwise-teacher-wide-protected-bias.json).

**Choose by the actual head on the wider validation split.** Replay all seven fixed physical recipes plus the pretrained model on the same 128 validation queries and 47,084-title index. For each query, score the union of all candidates with one pinned MiniLM cross-encoder score map. Require no increase in known Irrelevant top-ten slots, choose the highest known Exact count, then the fewest candidate replacements. Identity had **420 Exact / 40 Irrelevant** slots. Both protected fits and the filtered singleton-teacher float fit reached **423/40**. The filtered float fit won the tie with **6,109** replacements, versus **6,383/6,394** protected-fit replacements. The simple and upweighted broad fits tied identity on the known counts. This is validation selection, not evidence of a held-out final-head gain. [All validation metrics](esci-minilm-8-pairwise-wide-served-selection.json).

```bash
X=experiments/single_result_edit
P=experiments/quantized_weight_edit
recipes=("$P/esci-minilm-8-pairwise-wide.json"
         "$P/esci-minilm-8-pairwise-teacher-wide-singleton.json"
         "$P/esci-minilm-8-pairwise-teacher-wide-protected.json"
         "$P/esci-minilm-8-pairwise-teacher-wide-protected.json"
         "$P/esci-minilm-8-pairwise-teacher-wide-mix-1.json"
         "$P/esci-minilm-8-pairwise-teacher-wide-mix-4.json"
         "$P/esci-minilm-8-pairwise-teacher-wide.json")
modes=(float_query_training float_query_training float_query_training quantized_query_training
       float_query_training float_query_training float_query_training)
PYTHONPATH=. python "$X/esci_layernorm_select_served.py" --cache cache \
  --recipe "${recipes[@]}" --mode "${modes[@]}" --out "$X/esci-minilm-8-pairwise-wide-served-selection.json"
```
