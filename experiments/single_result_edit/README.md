# Edit one wrong retrieval result with one weight

**Question:** Can one existing parameter move one known missed relevant item into the first-stage top 500 while leaving other behavior unchanged?

This track uses public Wayfair WANDS Exact judgments, frozen E5-small-v2 product vectors for all 42,994 items, and the actual ONNX query encoder. It considers one missed Exact item at a time, in three fixed original-rank bands (501–520, 555–590, 700–850). Each trial restarts from the same original weights. The target item is selected by rank and label before testing edits; this is not a random sample of every possible missed match. The changed parameter is one scalar in the last LayerNorm bias of the query path. No product embeddings are rebuilt.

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

The strict sparse solution preserved top-500 membership and top-ten order on **all 32 guard queries** in the actual ONNX replay, not just the solver. The same constraints with **96** guard queries were infeasible for the preselected supports. We did not force equality of every score or ordering throughout the full top 500, and no tested global edit preserved all behavior on unseen queries. [Final scale](gamma.json), [single FFN weight](ffn.json), [strict guard on 32](protected-strict-near.json), [strict guard on 96](protected-strict-96.json).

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
