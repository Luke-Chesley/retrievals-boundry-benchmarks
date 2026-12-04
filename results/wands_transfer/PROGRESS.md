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
