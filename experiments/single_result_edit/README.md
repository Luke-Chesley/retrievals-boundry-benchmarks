# Edit one wrong retrieval result with one weight

[How the weights were picked](SELECTION.md) · [Token-embedding repairs](SELECTION.md#a-structurally-local-option-one-input-token-embedding-weight) · [Compact evidence table](STATUS.md) · [First one-weight result](#one-weight-exception-in-a-discrete-scorer) · [Cross-encoder replication](#crossed-encoders-and-catalogs-a-second-one-weight-exception).

**Question:** Can one existing parameter move one known missed relevant item into the first-stage top 500 while leaving other behavior unchanged?

**Answer so far:** In float32, the shared-weight repairs changed unrelated behavior. In int8, one existing weight repaired a selected miss with **all 479 other benchmark queries bit-for-bit unchanged**, but changed many other scores for the target query and did not preserve all new queries. If exactly one query–item score is supposed to change, use a keyed override instead of rewriting the shared model. The fixed top-500 limit still implies a displacement on the target query.

**Retail two-stage replay (Amazon ESCI):** Among 51 judged Exact candidates missed at ranks 501–2,000, only one made the frozen reranker's top ten when injected into the baseline top 500. A real E5 weight edit admitted that item (#538 → #500), placing it at MiniLM #7 and increasing known Exact head slots from four to five. A different coordinate also recovered it through a 24-of-64-cell approximate index, but the fixed-index audit flagged changes in 33 of 7,676 other query results. See the [admission sweep](esci-reranker-wide-admission.json), [physical edit](esci-downstream-selected-edit-query.json), and [how the index-aware coordinates were selected](SELECTION.md#select-weights-for-both-admission-gates).

**What carried across retrievers:** On the same ESCI split, E5, BGE, and MiniLM left different judged misses that mattered to the frozen reranker. One MiniLM scalar surfaced two Exact products for one query (known Exact **5 → 7**), but the deeper item passed only one of four new wording variants. A BGE two-scalar composition did not beat its best single scalar under fixed singleton reranker scores. [Cross-model comparison](SELECTION.md#a-different-retriever-leaves-different-repair-opportunities) · [Ordered, reproducible coordinates](selection-records.json).

**When a small edit is not a small intervention:** The 32-weight MiniLM pairwise fit improved Exact recall@500 on the original split and added two known Exact items in the served head, but displaced 8,443 candidates. On fresh queries it removed two known Exact results from the head despite increasing Exact recall@500. Judged nDCG@500 did not improve consistently across the two splits. The separate learned tail gate added four known Exact candidates on both splits, yet its served head moved from net **+3** Exact on the first split to **−1** on the second. [Stored weights and full head replay](esci-minilm-8-pairwise-head.json) · [Gate transfer](esci-pairwise-tail-gate-minilm-transfer.json).

### Reproduce on CPU

Run from the repository root. The dependency file includes the pinned ONNX, tokenizer and numerical packages. First runs fetch public model/data snapshots and build a reusable local cache. Weight recipes list zero-based initializer coordinates and signed stored deltas; the repository does not distribute modified checkpoints.

```sh
python -m pip install -r requirements-semantic-relevance.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
python experiments/single_result_edit/reranker_esci_wide_admission.py --cache cache
python experiments/single_result_edit/selection_records.py
python -m unittest discover -s tests
```

The [selection guide](SELECTION.md) gives the exact command and artifact for each result, including negative controls. Comparisons distinguish recall, fixed candidate-set churn, graded retrieval rank, and the final reranker head.

The original WANDS experiments use public Wayfair WANDS Exact judgments, frozen E5-small-v2 product vectors for all 42,994 items, and the actual ONNX query encoder. It considers one missed Exact item at a time, in three fixed original-rank bands (501–520, 555–590, 700–850). Each trial restarts from the same original weights. The target item is selected by rank and label before testing edits; this is not a random sample of every possible missed match. The changed parameter is one scalar in the last LayerNorm bias of the query path. No product embeddings are rebuilt.

An additive final bias changes the pooled unnormalized query vector by the same offset. Since the query norm is constant across products for a given query, rank-changing crossings can be solved on raw dot products along each of the 384 possible single-coordinate edits. Candidate edits are audited as full ONNX forwards. Two selection policies use only non-test guard queries: smallest absolute edit versus least top-500 churn among feasible candidates, with top-ten order and magnitude breaking ties. One global edit changes the query checkpoint for all requests. The exact-query-routed comparison uses the *same* edited checkpoint only for the target and by construction serves the untouched checkpoint everywhere else; this is a targeted override, not evidence of transfer.

A successful admission to a fixed-size candidate set must evict at least one item for that query. We distinguish: the target rank, other candidate changes on the target query, preservation of top-500 membership and top-ten order on other queries, and equality of their actual catalog scores. The 352 held-out WANDS queries are used only for the collateral audit, not for parameter selection; we do not publish original query/product text.

The parallel sparse optimization uses 4/8/16 candidate coordinates, minimizes total absolute parameter change, and requires the target in the top 500, exact top-500 set preservation and top-ten order on a guard set of 32 queries. A cutting-plane solver adds exact worst-inside/best-outside constraints as needed, checks the whole catalog and then physically replays the proposed weights. Constraints that hold on guard queries are not treated as a guarantee on unseen queries.

```sh
python experiments/single_result_edit/run.py --cache cache
python experiments/single_result_edit/protected.py --cache cache
```

## First outcome: the target moves; the global edit is not local

Changing **one** final LayerNorm bias float brought all three selected missed Exact items into rank **500**, from **504, 555, and 700**. The nearest case needed a change of just **−0.00562** to one weight and evicted a single item for the target query. Nevertheless, the **global** edit changed top-500 membership on **104 of 352 other queries**, changed top-ten order on **17**, and changed almost every audited score above a `1e-7` tolerance. The farther cases needed larger edits and changed top-500 membership on **all 352** other queries. Mean candidate replacements per other query were **0.33, 8.47, and 22.68** for the three cases respectively. The effects are measurable even though the nearest score changes are tiny (mean absolute change about 0.00002).

The single-weight patch can instead be routed to the **exact** target query; all 352 other queries are then **bitwise identical** by design, while the target query can still experience score and membership changes beyond the intended item. If literal one-score locality is the requirement, a separate exact-key `(query, item)` score override has that guarantee but is **not a model-weight edit**. At fixed 500 it still displaces an existing candidate on the target query. An approximate serving index would have to retrieve or explicitly inject that item before the override can take effect.

The sparse linear solver found the **rank-555** repair infeasible for its fixed 4/8/16-coordinate supports, target margin, and exact top-500/top-ten guard constraints. This rules out those supports and constraints, not every possible parameter or optimizer. [One-float results](results.json), [rank-555 constrained attempts](protected.json).

On the nearer rank-504 case, the first 16-coordinate approximate solver found a repair with fewer side effects than the one-weight edit: it still changed top-500 membership on **4 of 32 guard queries** and **71 of 352 held-out queries**, and changed top-ten order on 2 guard and 12 held-out queries. The float32 physical replay is the authority: a solver success is not certification that rankings stayed exact. [Near-case replay](protected-near.json).

## Can we make the same near-boundary repair more local?

Yes for **rank churn**, not for **unchanged scores**. On the same rank-504 miss:

| Global physical edit | Rank after edit | Other queries with top-500 membership changes | Other queries with changed top-ten order |
|---|---:|---:|---:|
| One final bias scalar | 500 | 104 / 352 | 17 / 352 |
| One guard-selected final scale scalar, modulated by channel activation | 500 | 66 / 352 | 7 / 352 |
| One guard-selected final FFN projection weight, modulated by neuron activation | 500 | 53 / 352 | 8 / 352 |
| Strict guard solver, 15 final bias scalars | 500 | 64 / 352 | 8 / 352 |

The FFN route computes the exact token-level effect before final normalization, then validates it by changing one actual ONNX projection weight. The best unit was about **2.4×** more active on the target than on the guard queries by mean absolute activation. It still changed scores on **every** unseen query; its smallest-magnitude alternative caused more side effects. Final-scale edits selected using guard churn also repaired the rank-555 and rank-700 misses, but moved membership on 326 and 338 other queries. Minimum scale edits for these harder cases landed at rank 501 on physical replay; they are not counted as repairs.

The strict sparse solution preserved top-500 membership and top-ten order on **all 32 guard queries** in the actual ONNX replay, not just the solver. The same 4/8/16-support search with **96** guard queries was infeasible; the separately logged wider-support follow-up below found a repair. We did not force equality of every score or ordering throughout the full top 500, and no tested global edit preserved all behavior on unseen queries. [Final scale](gamma.json), [single FFN weight](ffn.json), [strict guard on 32](protected-strict-near.json), [strict guard on 96](protected-strict-96.json).

### Why exact global score locality fails for a final-bias edit

In this index the 42,994 document embeddings span all **384** output dimensions. If every dot-product score for a protected query stays exactly the same, its normalized query vector must stay the same. Therefore the common final-bias change would have to be parallel to that query’s original pooled vector. Two noncollinear protected queries force the change to be zero. This argument is about exact real-valued scores with a fixed full index and **global final-bias** edits, not all parameter edits, a finite subset of documents, or tied rankings under floating-point arithmetic. [Span verification](span.json).

```sh
python experiments/single_result_edit/run.py --cache cache --kind gamma --out experiments/single_result_edit/gamma.json
python experiments/single_result_edit/ffn_weight.py --cache cache
python experiments/single_result_edit/protected.py --cache cache --strict --lo 501 --hi 520 --out experiments/single_result_edit/protected-strict-near.json
python experiments/single_result_edit/protected.py --cache cache --strict --lo 501 --hi 520 --guard 96 --out experiments/single_result_edit/protected-strict-96.json
python experiments/single_result_edit/span_audit.py --cache cache
```

## If the serving system allows a local index repair

For those same three missed Exact items, changing **one pre-normalization feature of the target product vector** and recomputing its cosine norm put each at rank 500 while preserving top-500 **membership** on all 352 other queries. This is an item-index edit, not a shared model parameter edit. Only that product’s score column changes: the changed item scored differently on 352 other queries in these tests, and the rank-555 and rank-700 treatments changed top-500 **order** on one and two other queries, respectively. An item-specific bias likewise preserved membership in this sample. There is no general guarantee for a product near many queries’ cutoffs.

The exact query–item overlay left every other score and every other query’s ranking unchanged in the full replay. If the actual requirement is to fix one confirmed mistake with literal locality, that is the practical choice. The model edits are the useful scientific probe. Optional guard-orthogonal inner-product corrections preserved the target-item score on their designated guard queries to numerical precision, but required a dense correction vector and still changed other scores for the same item. [Rank-504](item-edit.json), [rank-555](item-edit-mid.json), [rank-700](item-edit-hard.json).

```sh
python experiments/single_result_edit/item_edit.py --cache cache
python experiments/single_result_edit/item_edit.py --cache cache --lo 555 --hi 590 --out experiments/single_result_edit/item-edit-mid.json
python experiments/single_result_edit/item_edit.py --cache cache --lo 700 --hi 850 --out experiments/single_result_edit/item-edit-hard.json
```

## Replication, interference, and a margin above rank 500

- **More E5 targets.** A fixed census of 12 selected Exact misses across the three rank bands found a one-bias repair for **11/12**, under a per-float change cap of 0.8. For the four shallow misses, the best guard-selected edits changed top-500 membership on **104 to 341** of 352 other queries. For the seven repaired targets in the deeper two bands, membership changed on **347 to 352** other queries. One rank-710 miss had no one-weight solution under the cap. This is a scoped census by rank band, not a population estimate. [Twelve-case replay](beta-census.json).
- **Buffer.** The nearest E5 miss can be moved above the cutoff with one physical weight, but the tradeoff worsens. Moving 504 → **490** changes membership on **215/352** other queries; moving 504 → **450** changes it on **342/352**. The rank-500 version sits exactly at the post-edit cutoff; it has no positive margin over the score in slot 500. [Rank buffer sweep](buffered.json).
- **More exposure for an index edit.** In a preselected stress case where the target product is near three other calibration queries’ cutoffs, the rank-722 miss moved to 500. A global score bump for just that item changed one held-out top-500 **set**; the one-feature item edit changed none but changed two top-500 **orders**. The exact-pair override changed neither. [Shared-item stress](item-edit-stress.json).
- **Different retriever and domain.** BGE-small on the full 57,638-document FiQA corpus repaired three known-Relevant training misses from **511, 565, and 737** to 500 using one physical float per target. The nearest edit changed membership for **597/648** official test queries, the other two for **648/648**. This repeats the global locality problem on finance search, not just shopping search. [BGE/FiQA single repairs](bge-fiqa.json).

```sh
python experiments/single_result_edit/run.py --cache cache --targets-per-band 4 --candidates 24 --out experiments/single_result_edit/beta-census.json
python experiments/single_result_edit/buffered.py --cache cache
python experiments/single_result_edit/item_edit.py --cache cache --stress --lo 501 --hi 850 --out experiments/single_result_edit/item-edit-stress.json
python experiments/single_result_edit/bge_transfer.py --cache cache
```

## When single-weight fixes fail, and what a low-rank edit can preserve

The quantized **MiniLM cross-encoder** supplied a different failure mode: one judged acceptable item trailed a complement for the same query by **0.03344 logit**. Holding the other classifier parameters and quantization fixed, the largest possible gain from rewriting one stored classifier byte over its entire range was **0.00142**. Even the best 32 byte changes could supply only **0.03115**. The smallest support for a buffered repair was **40 bytes** under the exact integer-matmul sensitivity calculation, and that physical replay reversed the pair. It changed **all 8,309** held-out judged pair scores and top-ten order for 37 of 400 queries. This bound applies only to the **final classifier supports with quantization fixed**, not upstream nonlinear parameters. [Practical 32-step scan](cross-encoder.json), [full integer sensitivity bound](cross-sparse-expanded.json).

E5’s **activation-null-space** experiment instead made the edit orthogonal to every final-FFN token state observed on the guard queries. A rank-one edit supported by 256 stored weights moved the rank-504 target into slot 500 with **no guard top-500 set or top-ten-order changes**, but 73 unseen sets moved. A dense rank-one edit changing 1,536 floats also made the repair; 18 of 32 guard queries were bit-for-bit unchanged and only 4 of 1.38 million guard scores changed by more than `1e-7`. It still changed membership on 58 of 352 unseen queries. Supports of 16 or 64 could not isolate the target’s response from the protected token row span; with 96 guard queries, no tested solution reached the slot under the norm cap. **Low rank is not the same as few parameters or locality on unseen queries.** [Null-space physical replay](rank-one-null.json).

Expanding the FFN single-parameter shortlist from 48 to 192 coordinates improved the guard-locality count from **2 to 1** changed sets but worsened unseen churn from **53 to 66**. Applying the same activation-based one-weight method to the rank-555 miss repaired it but still changed membership on **all 352** unseen WANDS queries. Picking the safest edit on a guard panel is itself selection on that panel. [Larger shortlist](ffn-expanded.json), [rank-555 FFN edit](ffn-mid.json).

```sh
python experiments/single_result_edit/cross_encoder_weight.py --cache cache
python experiments/single_result_edit/cross_sparse.py --cache cache --out experiments/single_result_edit/cross-sparse-expanded.json
python experiments/single_result_edit/rank_one_null.py --cache cache
python experiments/single_result_edit/ffn_weight.py --cache cache --proposals 96 --out experiments/single_result_edit/ffn-expanded.json
python experiments/single_result_edit/ffn_weight.py --cache cache --lo 555 --hi 590 --out experiments/single_result_edit/ffn-mid.json
```

## Does a successful local edit carry across reformulations?

For the rank-504 case, eight authored versions kept the entity terms but added casing, punctuation, or generic phrases. Their frozen ranks ranged from **74 to 936** even though query-embedding cosine to the original was **0.951–1.000**. The existing single-weight patches admitted the previously missed target for the original and its capitalization variant. They did **not** bring the two hard “I need …” and “shopping for …” phrasings from 917/936 into the top 500. A cosine threshold of 0.96 routed 7 of the 8 phrasings, but none of the 352 unrelated held-out queries; that narrowed the intervention’s exposure without making it generalize. Exact normalized routing covered just the two casing variants. These rephrasings are authored perturbations, not new human relevance judgments. [Neighborhood replay](query-neighborhood.json), `python experiments/single_result_edit/query_neighborhood.py --cache cache`.

For three phrasings that initially miss (**504 / 917 / 936**), a shared bias edit can force all three in (**198 / 364 / 500**), but the smallest successful single-weight change is much larger (**+0.654**). It changes top-500 membership on **all 352** other queries and top-ten order on **339**. This is a concrete generality/locality tradeoff rather than a reason to widen the global edit. The analytic rank-interval search found three feasible coordinates under the fixed cap and then checked the selected weight physically. [Three-phrase global edit](robust-neighborhood.json).

The MiniLM inversion also resisted the upstream pooler: enumerating valid integer values in the continuous tanh/readout model gave just **0.00040** maximum correction for one pooler byte, versus the **0.03344** initial gap. Replaying the 120 most promising candidates with dynamic quantization still failed to reverse the gap; the best actual replay left the acceptable item **0.03274 logits** behind. This is an explicit nonlinear test, but not an exhaustive bound over quantization effects across all upstream weights. [Pooler linear screen](cross-pooler.json), [nonlinear/quantized pooler scan](cross-pooler-scan.json).

A single renormalized product-vector feature did **not** suffice for all three phrasings in the tested search. A single **item-score bias** did rescue them (ranks 183/342/500), changing top-500 membership on **1/352** other queries and top-500 order on **3/352**. Three separate exact query–item overlays rescued exactly these three scores and no others. At scale the choice depends on whether aliases are verified and the serving system can guarantee target candidate inclusion; the results do not support silently applying a global model edit for a known catalog exception. [Three-phrase item-side replay](robust-item.json), `python experiments/single_result_edit/robust_item.py --cache cache`.

## Exact-score and exact-membership impossibility checks

The span argument strengthens beyond final bias: with this fixed dot-product index, **any query-vector edit** that changes one target item’s score must also change another item’s score for the same query. For each of the three targets, the document matrix with that item row removed still spans all 384 dimensions. If all other item scores agree, the two query vectors are necessarily equal, so the target score cannot differ. The dual test shows all 384 directions are still spanned by all other query vectors when the target query is excluded, so a fixed item-vector change cannot affect exactly this one query score either on the full corpus set. These are exact real-valued statements about query or item changes on just one side of the dot-product scorer, not about the overlay or coordinated transformations of both sides. [Leave-one-target-out span checks](span.json).

For the weaker requirement “preserve membership on all 352 other queries,” the final-bias classifier allowed an exhaustive **signed-coordinate** audit with a bound of 0.8. Of 768 directions, **388** could admit the rank-504 target and **140** could admit the rank-555 target. For **every** target-feasible direction in both trials, an originally admitted item and originally excluded item on some protected query had already reversed before the earliest possible target entry. The offending pairwise inequality is affine in the signed update, so it stays violated at larger steps in that direction. No one-coordinate global final-bias update under this cap can meet both membership and repair constraints on these stored vectors. This is a retrospective failure certificate for two cases, not another selection on test nor a proof about other layers. [Rank 504 certificate](membership-certificate.json), [rank 555 certificate](membership-certificate-mid.json).

The original cross-encoder inversion is not unique. A fit-only census used one acceptable-vs-complement inversion per eligible query, each with a gap between 0.03 and 0.30 logits. Across **48** cases the exact fixed-classifier sensitivity calculation needed **34–106 stored weight changes** to clear a +0.003 buffer. Two physical examples, at 34 and 81 weights, fixed their target inversions but changed **every** held-out pair score and changed top-ten order on **30** and **74** of 400 judged query lists. This is a calibration-head limitation in this pinned architecture, not an impossibility proof for cross-encoder editing in general. [Head-inversion census](cross-census.json), `python experiments/single_result_edit/cross_census.py --cache cache`.

### Practical interpretation

- For an audited one-off exception, use an explicit query–item correction with a known product ID and confidence in the query interpretation. Verify target availability inside the shortlist or inject it explicitly.
- For a shared parameter update, audit a fresh, representative collection of query lists, the identities/labels of evicted candidates, and rank buffers. Preserving a finite guard set or improving one offline ranking does not establish safety for the rest of the traffic.
- The benchmark measures score and ranking changes on public data. It cannot tell whether an intervention improves commercial fill, CTR, conversion, or revenue.

## The inverse problem: remove a returned wrong result

The same one-bias mechanism could push a known Irrelevant result from **500 → 501**, **400 → 501**, and **10 → 11** in three prespecified bands. The corresponding globally applied edits changed top-500 membership on **47**, **352**, and **309** of the 352 other queries. The top-ten correction moved top-ten order on **87** other queries. This is the complementary test for a bad item being shown, rather than a good item being missed. It is not evidence that simply suppressing an item improves fill or business outcomes. [Physical removals](demotion.json), `python experiments/single_result_edit/demotion.py --cache cache`.

Ranking churn is not the same as a measured relevance loss. On the near rank-504 repair, the final-bias edit added one and dropped **two** known Exact items on other query lists; the selected FFN edit added two and dropped **one**. The great majority of moves were unjudged. Across the larger rank-700 one-bias repair, **29** test queries lost a net known Exact candidate even though macro-average judged Exact recall changed by only **+0.12 points**. Averages can mask local harm, and unjudged changes are not interpreted as irrelevant. [Label-aware churn audit](judgment-audit.json), `python experiments/single_result_edit/judgment_audit.py --cache cache`.

### More protected queries, with a wider support

Allowing 32/64/128 *candidate* coordinates made the strict **96-query** guard case feasible. The 64-coordinate search changed just **22 actual floats**, moved the target from 504 to 500, and **preserved both set and top-ten order on all 96 guards** in physical replay. It changed top-500 membership on **52/352** other unseen queries. The larger allowed support found a sparser feasible solution than the 32-coordinate search because it had more directions to choose from. A strict rank guard is possible on a known set, but exact score invariance and generalization are different goals. [96-query wider support](protected-large-96.json).

```sh
python experiments/single_result_edit/protected.py --cache cache --strict --lo 501 --hi 520 --guard 96 --supports 32 64 128 --out experiments/single_result_edit/protected-large-96.json
python experiments/single_result_edit/report.py
```

### Closed-cohort ranks versus strict rank order

An exploratory optimization treated **all 479 other WANDS queries as constraints**, leaving no unseen evaluation queries. The initial solution with unrestricted candidate support changed 96 biases and fixed 504 → 500. Physical replay preserved top-ten order on all 479 queries but changed membership on **one**; the mathematical solution alone was not accepted as certification. Separately, requiring **full top-500 order**, rather than membership plus top-ten order, was infeasible even on 32 guard queries for the tried 64/128/384 supports and target-margin constraints. [Initial closed-cohort replay](protected-whole-cohort.json), [full-order guard results](protected-full-order.json). These are different notions of “untouched.”

The closed-cohort float discrepancy was itself re-tested: feed the observed violating boundary comparison back into the optimization, then rerun the physical graph. The initial solution was one membership failure short; the tightened solution still changed **two** of the 479 sets and top-ten order on **one**. The next tightened problem was infeasible. No closed-cohort patch tested here satisfies all the rank constraints. This is an important difference between a numerical solution in the linearized scoring space and an actually certified serving outcome. [Float-correction replay](float-guard.json).

```sh
python experiments/single_result_edit/protected.py --cache cache --strict --lo 501 --hi 520 --guard 96 --supports 32 64 128 --out experiments/single_result_edit/protected-large-96.json
python experiments/single_result_edit/protected.py --cache cache --strict --closed-cohort --lo 501 --hi 520 --guard 479 --supports 128 256 384 --out experiments/single_result_edit/protected-whole-cohort.json
python experiments/single_result_edit/protected.py --cache cache --strict --full-order --lo 501 --hi 520 --guard 32 --supports 64 128 384 --out experiments/single_result_edit/protected-full-order.json
python experiments/single_result_edit/float_guard.py --cache cache
python experiments/single_result_edit/report.py
```

When the two stricter patches were applied to **256 external ESCI queries** against the same WANDS index, neither preserved candidate membership: the 96-guard solution changed **60/256** sets; the almost-perfect 479-query closed-cohort solution changed **41/256**. This is a rank-stability probe on new strings, not cross-catalog relevance evaluation. None were used in the constraint solve. [Out-of-cohort rank drift](guard-transfer.json), `python experiments/single_result_edit/guard_transfer.py --cache cache`.

## Serving precision and batch context are part of the experiment

**Index precision.** In exhaustive row-wise int8 cosine replay, the float near-miss at rank 504 already lands at rank 469–475 before editing. For the harder rank-700 case, the exact-float repair to 500 fails under either tested int8 mode (**502**); the stronger edit targeting exact-float rank 490 survives (**497**), with the previously measured increase in collateral changes. Rank-555 results are in between. Calibrate against the actual index and require a margin; do not treat this quantization test as a measured ANN recall benchmark. [Near](quantized-index.json), [mid](quantized-index-mid.json), [deep](quantized-index-hard.json).

**Dynamic MiniLM batches.** The 40-byte head patch’s original +0.003 margin did not hold. On the same two labeled pairs alone and ten new mixed batches it was positive just **1/11** times; that context had already been positive without the edit. Even when padding was fixed at 96 tokens, simply changing co-batch examples materially changed the score gap, and none of those eight edited contexts flipped. Changing only padding for the two same pairs also moved the margin. This is about the pinned dynamically quantized inference graph, not all cross-encoder serving. [Batch replays](batch-stability.json), [padding and composition controls](batch-controls.json).

**Fit across batches.** An integer program fit a buffered ordering on nine design contexts. With the same fixed ranking head, the 8/32/64-coordinate supports were infeasible. The physically selected fit used **113 actual classifier weights**, and the acceptable pair ranked above the complement in **9/13** unseen batch contexts, versus **5/13** unedited. It still failed four contexts and changed all 8,309 held-out pair scores and the top-ten order in **179/400** other judged query lists. More robust than the fragile one-batch patch is not the same as local or production-safe. [Batch-robust fit](robust-batches.json).

```sh
python experiments/single_result_edit/quantized_index.py --cache cache
python experiments/single_result_edit/quantized_index.py --cache cache --lo 555 --hi 590 --cuts 500 490 --out experiments/single_result_edit/quantized-index-mid.json
python experiments/single_result_edit/quantized_index.py --cache cache --lo 700 --hi 850 --cuts 500 490 --out experiments/single_result_edit/quantized-index-hard.json
python experiments/single_result_edit/batch_stability.py --cache cache
python experiments/single_result_edit/batch_controls.py --cache cache
python experiments/single_result_edit/robust_batches.py --cache cache
```

## One-weight exception in a discrete scorer

**Yes in one carefully scoped case, for other queries.** An actual edit of **+0.00004916** to one final E5 bias moved a missed Exact item from **503 to 499** in the int8 query-and-item cosine replay. **All 479 other query code vectors, all 20,594,126 other-query scores, and all 479 other rankings were bit-for-bit identical.** This was **one of six** eligible near-cutoff targets in the conservative search. It did **not** isolate the score of just the target product: 42,956 other product scores for the *target query* changed. [Physical int8 result](quantized-plateau.json).

Rounding into int8 bins is discontinuous. The small shared edit pushed the target query through a bin boundary in one dimension, while each other query stayed in its original bins on this closed cohort. That is why it does not contradict the real-valued dot-product span argument above. It is **not** a guarantee for future queries, another index, or a continuous cosine scorer. The target stayed at rank **513** in the float32 scorer after this exact edit. Scaling the edit down by 5% failed to admit it even in int8; increasing it by 5% still worked in physical replay, while a +25% symbolic perturbation changed two other query code vectors. [Perturbation window](plateau-window.json). To investigate a deployed quantized system, test on its actual encoding and held-out traffic rather than treating the closed-cohort result as a safety guarantee.

```sh
python experiments/single_result_edit/quantized_plateau.py --cache cache
python experiments/single_result_edit/plateau_window.py --cache cache
```

The exact same int8 edit, replayed against the same index on **500 independently sampled ESCI query strings** absent from the WANDS cohort, preserved **498/500** score rows bit-for-bit. It changed top-500 membership for **one** external query and top-ten order for **two**. So the finite-cohort success is genuine and also does not generalize perfectly. [500-query transfer](plateau-transfer.json), `python experiments/single_result_edit/plateau_transfer.py --cache cache`.

### How wide is that exception?

- In the same exhaustive-cosine simulation, signed **6-bit** rounding allowed one physical edit to move a different near miss **502 → 492**, with all other 479 score rows identical (**1 of 8** sampled near misses). At **8 bits**, the verified 503 → 499 case is **1 of 6**. At **10 bits**, none of the six eligible cases passed the conservative screen. Baseline judged Exact recall@500 remained within 0.05 points of float32 in each of these particular replays; this does not pick a production quantizer. [Precision sweep](precision-sweep.json).
- Widening the closed-cohort guard to include **256 added queries** kept the same int8 patch feasible and physically preserved the **735** guarded code vectors. Requiring protection for **500 or 1,000** added queries eliminated that option, and no other eligible target had a passing one-float proposal. [Guard size replay](plateau-scale.json).
- Trying **two** individually safe code-bin switches together found no additional closed-cohort repair in these six cases. This tests a limited conservative search, not a bound on all coordinated edits. [Two-coordinate audit](quantized-pairs.json).

### Related model-editing ideas

[AlphaEdit (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html) constrains edit locality using the null space of protected representations; the token-state guard above is analogous but tests a different, dense retrieval problem. [SERAC (ICML 2022)](https://arxiv.org/abs/2206.06520) uses an explicit memory and a scope decision instead of relying entirely on a shared parameter edit. The exact query–item overlay here is a simpler retrieval analogue, not an implementation or replication of either paper.

```sh
python experiments/single_result_edit/precision_sweep.py --cache cache
python experiments/single_result_edit/plateau_scale.py --cache cache
python experiments/single_result_edit/quantized_pairs.py --cache cache
```

The exception did not replicate under every quantizer or encoder. With **fixed per-channel int8 query scales** calibrated on 32 fit queries, none of seven eligible WANDS misses had a passing one-weight proposal. The **BGE / FiQA** row-wise int8 replay against 57,638 documents had two eligible misses (ranks 509 and 517), and neither passed the conservative screen with all other query codes protected. These are small diagnostic samples; they indicate dependence on exact score and quantization geometry, not that these encoders categorically cannot do it. [Static-scale WANDS](static-quantization.json), [BGE FiQA int8](bge-plateau.json).

```sh
python experiments/single_result_edit/static_quantization.py --cache cache
python experiments/single_result_edit/bge_plateau.py --cache cache
```

### Searching for and composing local effects

Across 768 signed directions, a conservative map of the first isolated int8 bin crossings found **719 events across 380 queries**. Of these events, 376 changed candidate membership, 11 admitted a judged Exact, and 24 removed a judged Irrelevant. These are retrospective event counts, not independent success rates or net gains; unjudged replacements are not necessarily good. Eight selected events were physically replayed. All matched their forecasts while preserving the other 479 query codes and rankings. In the 503 → 499 case specifically, the edit added **one Exact and one Irrelevant**, and evicted **two Substitutes**. So improving the nominated result did not cleanly improve the full candidate list. [Event map](quantized-event-map.json) · [Target swaps](plateau-window.json).

Applying **five distinct bias edits together** reproduced all five individually edited target query codes and preserved all scores and rankings for the other **475 WANDS queries**. Four targets admitted a known Exact, and a fifth removed a known Irrelevant. One target also admitted an Irrelevant. On 500 new ESCI query strings scored against the unchanged WANDS index, **492** score rows remained bit-for-bit identical and **six** top-500 sets changed. Separately, scanning a single weight for a simultaneous repair of two preselected near misses found no edit satisfying both in the tested windows. [Five-edit replay](plateau-composition.json) · [Two targets, one weight](two-queries-one-weight.json).

The fixed-score span check still applies after quantization: at 6, 8 and 10 bits the other vectors had numerical rank 384 after every sampled query or document removal. The plateau finds a query-local effect on a finite cohort; it is not an item-local score change within that query. For a guaranteed one-pair score change, use the explicit query–item override instead. [Quantized span audit](span.json).

```sh
python experiments/single_result_edit/quantized_event_map.py --cache cache
python experiments/single_result_edit/plateau_composition.py --cache cache --external 500
python experiments/single_result_edit/two_queries_one_weight.py --cache cache
```

With a requested budget of 20, the same search found **15** distinct edits that could be composed. A physical replay again reproduced every individually edited target code and preserved the other **465** WANDS score rows and rankings. Across the 15 targets the top 500 admitted **seven judged Exact** results and removed **12 judged Irrelevant** results, with **two judged Irrelevant** additions and no Exact removals. On the same 500 external strings, **17 score rows** and **12 top-500 sets** changed. This was a retrospective selection using WANDS judgments and whole-cohort guards, not an unbiased estimate of gain on new queries. [Larger composition](plateau-composition-20.json).

```sh
python experiments/single_result_edit/plateau_composition.py --cache cache --edits 20 --external 500 --out experiments/single_result_edit/plateau-composition-20.json
```

**Cross-catalog transfer:** Freeze both WANDS-selected patches and replay the E5 query encoder on all **648 FiQA test queries** against the full **57,638-document FiQA index**. The five-weight patch changed seven top-500 sets; the 15-weight patch changed 23. No query's judged binary recall@500 moved under either edit, though both changed rankings. This is a stronger test of non-interference than swapping query strings against the original catalog, and it did not preserve exact locality. [FiQA replay](composition-fiqa.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/composition_fiqa.py --cache cache
```

### Two weights on the same channel

A LayerNorm scale change is modulated by the query's activation; a bias change is a constant offset. I solved the two-variable problem on one final E5 channel at a time, requiring unchanged int8 bins for every other guarded query and maximizing the margin to their bin boundaries. Physical ONNX replay repaired **two of six** selected misses. One missed Exact moved **501 → 500**, with unchanged protected codes for all **479** other WANDS queries and **256** added guard strings; it made one candidate swap with no judged Irrelevant addition or Exact removal. The prior **503 → 499** repair also survived a stronger **979-query** guard with two weights, where the one-bias search had no passing proposal. That still changed codes for **3 of 250** unconstrained external queries and had the same target-list tradeoff (one Exact and one Irrelevant admitted). Ranking locality in a chosen cohort is not unseen-query isolation. [Affine replay](affine-plateau.json).

```sh
python experiments/single_result_edit/affine_plateau.py --cache cache
```

**Serving replay for the 15-edit patch.** Reducing the batch from 64 to 16, changing two CPU inference threads to one, or reversing the query order did not change any of the 480 baseline or edited int8 code rows. Disabling ONNX graph optimizations changed ten baseline code rows and 13 edited code rows relative to the optimized runtime, and eight edited candidate sets differed. Comparing base versus edited within that unoptimized runtime, three of the original 15 targeted effects disappeared and no additional query was affected. Pin the serving kernel as well as the checkpoint and quantizer. [Runtime controls](plateau-runtime.json).

```sh
python experiments/single_result_edit/plateau_runtime.py --cache cache
```

### Can one scale weight do the cleaner repair?

Yes for the **501 → 500** case. Restricting the same interval search to one LayerNorm scale float (no bias) kept the **479 other WANDS codes and 256 added guard codes** identical. Just one candidate was replaced on the target query, admitting the nominated Exact, with no judged Irrelevant added. The single-scale repair changed **7 of 494** remaining external code rows. It did not pass the 500-extra-query guard. No other tested miss had a passing single-scale proposal, including the **503 → 499** case helped by a beta+gamma pair under the stronger guard. [Single-scale replay](gamma-plateau.json).

```sh
python experiments/single_result_edit/gamma_plateau.py --cache cache
```

### Wider guards and two-channel controls

I selected six isolated edits with the rule “no known Exact loss or net Irrelevant increase,” using no held-out external relevance labels. I recomputed the patch with zero, 128, or 256 added guard strings, then tested the **same disjoint 500 external strings** against WANDS each time. Each patch physically reproduced its six individual target code changes without moving any guarded code. More guards narrowed the set of proposed improvements and slightly reduced the already small unrelated churn on this split; they did not eliminate it.

| Extra guard strings | Eligible helpful events | Judged Exact added | Judged Irrelevant removed | Held-out lists changed |
|---:|---:|---:|---:|---:|
| 0 | 16 | 6 | 3 | 4 / 500 |
| 128 | 11 | 5 | 4 | 3 / 500 |
| 256 | 8 | 4 | 3 | 3 / 500 |

[Guarded composition](guarded-composition.json). In a separate search, I tried two individually guarded affine channels (up to four weights) that each improved the target rank without admitting the missed item on their own. This limited screen found **no additional joint-only repair** among six near-cutoff targets with the 256-string guard. [Two-channel search](paired-affine-plateau.json).

```sh
python experiments/single_result_edit/guarded_composition.py --cache cache
python experiments/single_result_edit/paired_affine_plateau.py --cache cache
```

### Why changing both towers is not enough for an exact one-score edit

The earlier span check holds one tower fixed. There is a stronger limit for a **fixed-width dot-product scorer**: an arbitrary re-encoding of *both* towers still produces a score matrix of rank at most the embedding dimension. If the score block excluding the one target query and one target item already has full rank, the remaining off-target scores determine the missing target score. For a width-d invertible minor A in that block, adding the target's off-diagonal scores b and c makes the target score equal to `c A⁻¹ b` in any rank-d completion. An isolated change to that score would raise the rank.

The [numerical audit](rank-completion.json) for the three original WANDS targets confirmed rank **384 → 385** when adding `1e-5`, `1e-4` or `1e-3` to only the target score, using either float or row-int8 normalized factors and evaluating their exact-dot score model in float64. This is not a claim about the numerical rank of an already rounded float32 output matrix, and it is not a claim that ranks must change elsewhere. It explains why the verified int8 exception is query-local on a finite cohort but changes many scores **within** the target query. An additive score term explicitly keyed by query and item escapes the fixed-width constraint.

```sh
python experiments/single_result_edit/rank_completion.py --cache cache
```

### If only other rankings must stay unchanged: one item-index bias

A single positive offset attached to an indexed item is not an existing E5 weight. It changes that item's score for every query, but can leave rankings unchanged whenever the offset is smaller than the item's nearest relevant rank boundary. I swept **4,620 judged Exact misses at ranks 501–2,000** and computed the smallest buffered offset to enter the target's top 500. For each offset I checked other-query membership and, separately, their complete ranked top 500.

| Starting rank | Exact misses | Could preserve every other top-500 set | Could preserve every other complete top-500 order |
|---|---:|---:|---:|
| 501–520 | 179 | 153 | 12 |
| 521–600 | 672 | 282 | 20 |
| 601–2,000 | 3,769 | 234 | 38 |

Three actual score-matrix replays at **501, 553, and 784** reached rank 500 with all **479** other ordered lists intact, but changed that product's score on **all 479** other queries. The 553 and 784 replays replaced judged Irrelevant items; the 501 replay replaced another Exact, so that case had no net gain in Exact count. Across the 70 order-preserving opportunities, the evictee was Exact in 14 and unjudged in 32.

Selecting offsets that protected only the design queries was much less reliable: **108 of 129** design-eligible ordered-list edits lacked the same margin on the full cohort. In three prespecified minimum-offset held-out replays, two held all 352 lists exactly, and the third reordered two without changing either list's members. The use case is “scores may change, candidate behavior must be audited,” not guaranteed score locality. [Item-bias census](item-bias-census.json).

```sh
python experiments/single_result_edit/item_bias_census.py --cache cache
```

**False-positive removal.** The corresponding negative item bias can drop a judged Irrelevant item from the candidate set. Across **16,157** judged Irrelevant query–item pairs already in the top 500, **2,586** had a buffered offset preserving every other membership set, and **229** also preserved every other full top-500 order. Only **22** of those 229 would replace the bad result with a judged Exact at the boundary, so demotion alone should not be treated as a clean gain. Three verified examples demoted the wrong item from rank **245**, **478**, or **499** to **501** and admitted an Exact without changing any of the other 479 ordered lists. All 479 other queries' scores for that product still changed. [Demotion census](item-demotion-census.json).

```sh
python experiments/single_result_edit/item_demotion_census.py --cache cache
```

I also screened **302** explicit two-item swaps: remove a chosen Irrelevant at rank 481–499 and admit a chosen Exact at rank 502–520. Neither item offset alone can make that specific swap, because one would evict the current rank-500 item and the other would admit the current rank-501 item. No two-offset point passed the conservative bounds for protecting every other ordered list in this slice. The exact query–item override remains preferable when you need this precise swap without global score changes. [Paired item offsets](paired-item-bias.json).

```sh
python experiments/single_result_edit/paired_item_bias.py --cache cache
```

### Crossed encoders and catalogs: a second one-weight exception

I crossed E5 and BGE with WANDS and FiQA, protecting all other query codes in each cohort. The target is a judged positive originally ranked 501–520 for each configuration. A different encoder or score width can put different positives near that cutoff, so the fractions are diagnostic, not head-to-head success estimates on a fixed set of errors.

| Encoder and catalog | 8-bit physical repairs / eligible cases |
|---|---:|
| [E5 / WANDS](crossover-e5-wands.json) | 1 / 6 |
| [BGE / WANDS](crossover-bge-wands.json) | 0 / 12 |
| [E5 / FiQA](crossover-e5-fiqa.json) | 0 / 3 |
| [BGE / FiQA](crossover-bge-fiqa.json) | 0 / 2 |

On **BGE / FiQA at 10-bit row-wise precision**, changing one actual final bias by **−0.00001507** moved one judged relevant result **501 → 499** (one of two cases). All **775** other query code rows were identical against the full **57,638-document** FiQA catalog, but **57,566** other item scores within the target query changed. The same patch changed one top-500 set on **480 external WANDS strings** against the FiQA catalog. It did not repair that target under [float32, 6-, 8-, or 12-bit scoring](crossover-precision-control.json). This replicates the finite-cohort mechanism on another model and task without suggesting that a particular precision is preferable. [BGE 10-bit replay and transfer](crossover-bge-fiqa-10.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/model_crossover.py --cache cache --model bge --dataset wands --out experiments/single_result_edit/crossover-bge-wands.json
PYTHONPATH=. python experiments/single_result_edit/model_crossover.py --cache cache --model bge --dataset fiqa --bits 10 --external-wands --out experiments/single_result_edit/crossover-bge-fiqa-10.json
PYTHONPATH=. python experiments/single_result_edit/crossover_precision_control.py --cache cache
```

The smaller-width sweep also found **two BGE / WANDS 6-bit** repairs (501 → 496, 502 → 500) out of ten opportunities, each with all 479 other codes unchanged. [At 10 bits on WANDS](crossover-bge-wands-10.json), the same encoder had zero repairs out of nine. In FiQA, [BGE at 6 bits](crossover-bge-fiqa-6.json) had no eligible near-cutoff positive in the selection slice; E5 had [0/1 at 6 bits](crossover-e5-fiqa-6.json) and [0/2 at 10 bits](crossover-e5-fiqa-10.json). These nulls constrain the tested search, not every possible one-weight parameterization. [6-bit BGE / WANDS results](crossover-bge-wands-6.json).

**Frozen 6-bit BGE patches, independent finance queries.** The 501 → 496 repair had one target-list admission (judged Exact) and did not remove a judged Exact or add a judged Irrelevant. It also preserved every score on **648 independently sourced FiQA test strings** scored against the same WANDS item index, in addition to the 479 other WANDS guard queries. The 502 → 500 edit admitted a judged Exact and removed a judged Irrelevant, but changed three of those 648 external candidate sets. The first case is a stronger observed locality result, not a universal guarantee. Both still modify almost all other item scores for the target query. [6-bit transfer](crossover-bge-wands-6-transfer.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/model_crossover.py --cache cache --model bge --dataset wands --bits 6 --external-fiqa --out experiments/single_result_edit/crossover-bge-wands-6-transfer.json
```

**Cost of changing precision, with no model edit.** Across the two encoders and two catalogs, replacing float32 scoring with 6-bit row codes changed about **21–34 of 500 candidates per query on average**. At 10 bits the average was **1.3–2.1**. On BGE/WANDS, 6-bit replay changed the candidate set for every one of the 277 held-out queries with judged Exact results; mean Exact recall@500 was **0.44 percentage points lower** than float32 (paired 95% bootstrap interval **−1.32 to +0.18** points). That is why a counterexample at lower precision is not a reason to change a serving system's quantizer. [BGE/WANDS](precision-quality-bge-wands.json) · [E5/WANDS](precision-quality-e5-wands.json) · [BGE/FiQA](precision-quality-bge-fiqa.json) · [E5/FiQA](precision-quality-e5-fiqa.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/precision_quality.py --cache cache --model bge --dataset wands --out experiments/single_result_edit/precision-quality-bge-wands.json
```

**Frozen patches on independent retail strings.** Against the same WANDS item index, the better **501 → 496** edit changed top-500 membership on **3 of 2,000** disjoint ESCI strings; the **502 → 500** edit changed **8 of 2,000**. These are held-out candidate-stability checks, not ESCI judgments against WANDS products. The first patch had zero changes in the closed WANDS guard and the finance probe, but not in a larger, same-domain query sample. [2,000-query retail transfer](bge-wands-external.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/bge_wands_external.py --cache cache
```

**Approximate retrieval changes whether a boundary repair matters.** I froze a 128-cell IVF index over the BGE 6-bit WANDS document vectors and replayed both patched query encoders. For **501 → 496**, probing eight or more cells reproduced the candidate admission; with two or four cells that item was already in the approximate top 500 before editing. The **502 → 500** target was never newly admitted on the five tested operating points: two probes missed its cell altogether, and four through 32 already admitted it. No target changed which cells it probed. Average overlap with the exhaustive top 500 was **84.5%** at eight probes and **96.1%** at 32. An exact full-catalog correction is not automatically an incremental gain in approximate retrieval. [IVF replay](approximate-index-replay.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/approximate_index_replay.py --cache cache
```

**Do more in-domain guards help?** I widened the one-bias search using ESCI training-query strings, then scored 1,500 different ESCI test strings (disjoint from the earlier 2,000-string probe). Adding 1,024 training guards preserved all **1,503** protected codes for the **501 → 496** target, but selected the exact same stored weight and still changed **3/1,500** held-out candidate sets. For the **502 → 500** target, the one-bias options disappeared at 512 guards; the 0- and 128-guard versions changed **5/1,500** held-out sets. A broader guard can reject a fragile patch without giving a more transferable patch for the same target. [Bias guard transfer](bge-guard-transfer.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/bge_guard_transfer.py --cache cache
```

**Exact pair injection through the same approximate index.** An explicitly known query–item pair can bypass a missing IVF cell. On the two-probe operating point, the second target's item cell was never searched, so the global weight edit did not recover it; injecting the known pair added one Exact with no judged Exact loss or Irrelevant addition. For the first target at two probes, the item was already present. The override did nothing, whereas the weight edit removed two Exact candidates, added one Exact and one Irrelevant, and replaced three candidates total. At eight or more probes both methods admitted the first target with a single swap. This is a serving control for a **known** labeled error, not a missing-positive discovery method. [ANN injection comparison](ann-pair-override.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/ann_pair_override.py --cache cache
```

### How guard size changes the search space

I screened the first bin crossing in each signed bias direction, always protecting all other WANDS queries, and added up to 4,096 disjoint ESCI training strings. These are retrospective event counts, not rates of repair for preselected errors. A “favorable” event adds a judged Exact or removes a judged Irrelevant with no known Exact loss or net Irrelevant increase.

| Added retail guards | BGE/6-bit isolated WANDS events | BGE favorable | E5/8-bit isolated WANDS events | E5 favorable |
|---:|---:|---:|---:|---:|
| 0 | 761 | 45 | 719 | 16 |
| 512 | 331 | 21 | 344 | 10 |
| 1,024 | 221 | 17 | 222 | 7 |
| 4,096 | 63 | 6 | 53 | 2 |

The number of useful possibilities drops sharply as the protection set grows. The remaining events are proposals from the bin geometry, not guaranteed physical replays. [BGE sweep](guard-scaling-events-bge-6.json) · [E5 sweep](guard-scaling-events-e5-8.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/guard_scaling_events.py --cache cache --model bge --bits 6 --out experiments/single_result_edit/guard-scaling-events-bge-6.json
```

**Can one activation-scaled weight help with wider retail guards?** On the BGE/WANDS **502** case, a single scale weight achieved **502 → 500** while preserving **991** protected codes (479 WANDS + 512 retail). The one-bias search had no passing option under the 512 retail guards. The scale patch changed **2/1,500** held-out retail lists, versus **5/1,500** for the less-guarded one-bias patch. With 1,024 retail guards, the same case needed one scale plus one bias, preserving all **1,503** protected codes and again changing **2/1,500** held-out lists. For the **501 → 496** case, the wider affine patch did not improve the **3/1,500** external churn of the original single bias. [BGE scale and affine transfer](bge-affine-guard.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/bge_affine_guard.py --cache cache
```

**Physical replay at the largest guard.** I applied the two highest-priority favorable BGE proposals to the actual ONNX model, each as a separate one-float edit from the original checkpoint. Both reproduced their forecast and kept all **4,575** protected query codes unchanged. The stronger patch admitted **two judged Exact** results, with no Exact removed or Irrelevant added, within **four** target candidate replacements. It also left all **1,500** reserved ESCI test strings unchanged: **6,075** other queries in these combined checks. The second patch admitted one judged Exact via one candidate replacement, but changed **three** reserved lists. These were selected from mined near-boundary events in WANDS, not repairs guaranteed for a preselected mistake. The larger retail test remains essential before relying on either edit. [Physical wide-guard replays](guard-scaling-bge-physical.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/guard_scaling_events.py --cache cache --model bge --bits 6 --guards 4096 --physical 2 --audit 1500 --out experiments/single_result_edit/guard-scaling-bge-physical.json
```

**What the widest-guard weight changed.** The better patch was `encoder.layer.11.output.LayerNorm.bias[25]`, increased by about **0.00007945**. The target's 25th embedding code stepped from **7 to 8** (zero-based channel index); the two judged Exact items moved **510 → 500** and **511 → 497**. The other two admissions and all four evictions on that query were **unjudged**, not known negatives. The second patch stepped channel 366 from −1 to 0, admitted an Exact **501 → 496**, and displaced one Partial. [Physical bin and rank details](mined-patch-detail.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/mined_patch_detail.py --cache cache
```

**Runtime stability.** For this BGE channel-25 patch, changing the query batch size from 64 to 16, changing from two inference threads to one, reversing the query order, or disabling ONNX graph optimizations all produced the same WANDS code rows as the reference runtime. Each replay kept the other 479 WANDS queries unchanged and reproduced the target's four swaps. This holds for the tested CPU configuration, not every runtime or hardware backend. [Runtime control](bge-patch-runtime.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/bge_patch_runtime.py --cache cache
```

**Full independent retail test split.** I widened the audit from 1,500 reserved strings to **all 8,952 disjoint unique US ESCI-small test strings**, removing four strings that overlapped WANDS or training. The channel-25 edit changed **three** top-500 lists (**nine** candidate replacements in total); the channel-366 edit changed **seven**. The earlier 1,500-query probe is a subset of this larger audit, not extra independent evidence. These are candidate-stability checks on a fixed WANDS index, not labeled relevance estimates on the ESCI catalog. [Full retail audit](bge-full-retail.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/bge_full_retail.py --cache cache
```

**Does the widest-guard repair follow wording changes?** Uppercasing or surrounding whitespace preserved the same token IDs, and both BGE repairs carried over. Each of seven token-changing variants (including adding a question mark or “find”) kept its baseline query code and gained no target admissions from either frozen patch. I then optimized a single bias jointly over the original plus the token-distinct forms, with the other WANDS queries and optionally 1,024 retail guards held fixed. The re-fitted edits still recovered the original requests; none fully repaired an additional form that had a miss. One joint patch did promote **one of two** nominated items when a question mark was added, but the other still missed. These are heuristic reformulations of public queries, not newly judged examples. [Frozen replay](mined-patch-reformulations.json) · [Joint search](reformulation-guard-search.json).

```sh
PYTHONPATH=. python experiments/single_result_edit/mined_patch_reformulations.py --cache cache
PYTHONPATH=. python experiments/single_result_edit/reformulation_guard_search.py --cache cache
```
