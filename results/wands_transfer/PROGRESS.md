# Natural transfer: WANDS furniture search

No meaningful operational win from adding literal color contradictions to BM25. The lexical score remains useful for **ordering**, but is degenerate as a 95% exact-and-partial retention **gate**: the validation cutoff is zero and passes every held-out judged item. Pair coverage is itself informative.

## Protocol

- [Official Wayfair WANDS](https://github.com/wayfair/WANDS), pinned revision `3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5` and per-file SHA-256. 42,994 products, 480 queries, 233,448 annotation rows. Collapse duplicates with agreeing labels and discard 14 query–product pairs with conflicting labels, leaving 231,859 judged pairs. Normalized-query hashing selects 128 validation and 352 test queries.
- Labels are **Exact / Partial / Irrelevant**. Partial here is not equivalent to either Substitute or Complement in ESCI. Preserve it separately; never assume an unjudged pair is wrong. This is judged-list evaluation, not full-catalog recall.
- Compare the frozen score against conflict penalties and score-floor policies. Match single-valued named colors in query/title or normalized native catalog fields. Check core Color only, broader component fields, title/metadata agreement, union, and the unmodified ESCI rule union. Abstain when an evidence source supplies zero or multiple distinct colors. Select by validation irrelevant admission at ≥95% Exact and Partial validation retention, with a 0.25-point judged nDCG guard.

## BM25 test result

| Policy | Exact retained | Partial retained | Irrelevant passed | Judged nDCG@10 |
|---|---:|---:|---:|---:|
| Title BM25 | 100.00% | 100.00% | 100.00% | 70.63 |
| BM25 + core Color veto (validation pick) | 100.00% | 99.34% | 99.71% | 70.48 |
| BM25 + all component color fields veto | 99.96% | 98.16% | 99.55% | 70.49 |
| BM25 + unchanged ESCI rule union veto | 99.97% | 99.97% | 99.68% | 70.63 |

Broad structured conflicts flagged 175 Irrelevant, 1,891 Partial, and 9 Exact pairs. Title alone flagged 22 Irrelevant, 402 Partial, and no Exact. These are counts, not probabilities conditional on color correctness; older labels may consider a wrong-color version Partial. Catalog metadata increases coverage, but the gain does not justify universal rejection. The unchanged ESCI rules provide another low-coverage baseline, not evidence that complements transfer across datasets.

BM25 is the cheap coverage/ordering baseline. The ongoing companion uses the same pinned splits and policy grid with frozen E5, to test whether a dense score provides a useful operating point and whether attribute checks help when it already separates some negatives.

## Reproduce

`python wands_transfer.py --cache cache` for BM25; add `--models e5 --out results/wands_transfer/e5.json` for E5. [Machine-readable BM25 results](results.json). Use the semantic verifier dependencies. No raw titles, queries, or annotations are published here.

## Positive evidence instead of rejection

Promoting singleton metadata color matches **not already matched in the title** was the validation-selected option. It changed judged top-ten order for just **9 of 352** held-out queries. Change from title-only BM25: **+0.22 nDCG@10 points** overall (paired nominal interval −0.02 to +0.62) and **+3.40** on the 23 explicit single-color queries (−0.26 to +9.41). Both intervals include zero. Concatenating all available color terms gave +0.39 overall (−0.32 to +1.11) and changed top-ten order for 311 queries because appending fields alters corpus-wide lexical statistics and length normalization. Positive evidence is better controlled than a hard veto, not a confirmed improvement. [Aggregate variants and slices](positive-evidence.json); reproduce with `python wands_field_ranking.py --cache cache`.

## Full catalog: 2,000 → 500 boundary test

Retrieve 2,000 by title BM25 over all 42,994 products. Protect the original top 250; replace a contradictory tail item only with an explicit **core Color** confirmation from ranks 501–2,000 and when the lexical score loss is at most 25% of the query's top score. Compare caps 0/5/10/25/50; cap 25 was selected on validation by judged Exact recall@500 while allowing no more than 0.25 points of Partial recall loss. No candidate was treated as bad just because it lacked a judgment.

The selected cap made **227 swaps on 20 of 352** test queries, all in the single-color slice (23 queries). Overall judged Exact recall@500 rose **0.11 points** (nominal query-bootstrap 95% interval 0.00 to 0.31), Partial recall fell **0.02** (−0.07 to +0.01), and judgment coverage fell **0.01**. In the 23-query single-color slice the Exact gain was **1.63** (0.00 to +4.72) and Partial fell **0.37** (−0.99 to +0.20). Allowing 50 swaps admitted more new items with no additional known Exact recall. This does not establish that new candidates would reach the served top ten, or that these are effects on all products rather than the judged pool. [Aggregate full-catalog results](boundary.json); reproduce with `python wands_boundary.py --cache cache`.

### Matched-swap audit

The 227 metadata swaps admitted **five** judged Exact products, none removed. All the measured Exact gain came from **two** queries. But replacing the identical slots with the nearest lexical candidates just below rank 500 also added **five** Exact products across two queries. Macro recall differed (+1.63 versus +0.81 points on the 23-query slice) because different queries and positive denominators were involved. Both beat the single seeded score-bounded random control on counts. Metadata admitted 11 judged Irrelevant items versus 3 for nearest lexical; it also admitted 36 Partial versus 39. The result does **not** support adding color logic for these swaps over the cheaper lexical alternative. Most swaps involved unjudged items, so unseen relevant items could change the ordering. [Count-matched audit](boundary-control.json), `python wands_boundary_control.py --cache cache`.

## Dense transfer and matched controls

E5 title cosine made a usable gate on the same held-out WANDS queries: frozen irrelevant admission was **81.97%**, with **96.15% Exact and 93.43% Partial** retained at the frozen validation threshold. The selected mild core-color penalty changed irrelevant admission by only **−0.08 points**, Partial retention by **−0.10 points**, and judged nDCG@10 by **−0.007 points**. Neither reached the intended test Partial retention; applying the full core-color veto worsened irrelevant admission to **83.63%** after calibration. [Dense gate results](e5.json).

Across the **full catalog**, E5's validation-picked 50-swap cap executed 442 swaps on 22 test queries. Overall judged Exact recall@500 moved **+0.23 points** (nominal paired interval 0.00 to +0.64), Partial **−0.03**; the 23-query color slice gained **+3.45 Exact recall points** (0.00 to +9.81). The dense rule caps score loss at one quarter of the per-query top-2,000 score span instead of a fraction of maximum raw cosine. Fourteen newly admitted Exact items (versus 2 for nearest-rank and 4 for one fixed-seed random replacement) were concentrated in only **two** queries. The metadata rule also brought in 18 judged Irrelevants versus 11 for either control. This is evidence of a narrow benefit for certain queries, not a validated generic boundary policy. [Dense full-catalog replay](e5-boundary.json), [matched admission audit](e5-boundary-control.json). Run the boundary and control scripts with `--model e5` and different output paths to reproduce.
