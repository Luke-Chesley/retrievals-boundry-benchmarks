# Expanded ranking results

Entries are paired changes in nDCG@10 percentage points and nominal 95% bootstrap intervals.
ArguAna is new to this series; NFCorpus and SciFact are reused. No selection used test labels.

## scifact

300 test queries, 5183 documents. Candidate count: 500.

| Retriever | Method | vs frozen MiniLM |
|---|---|---:|
| e5 | retrieval | -0.61 [-3.32, +2.18] |
| e5 | bm25 | +3.87 [-0.27, +8.00] |
| e5 | rrf2 | +5.18 [+2.43, +7.86] |
| e5 | rrf3 | +5.87 [+3.35, +8.44] |


### Cross-encoder (e5, 256 hash-selected test queries)

| Method | vs fixed two-way fusion | vs learned fusion |
|---|---:|---:|
| ce | -1.89 [-5.21, +1.51] | n/a |
| ce_rrf | +0.84 [-1.27, +2.96] | n/a |
| minilm | -4.94 [-8.07, -1.83] | n/a |

Label oracle rows are hindsight ceilings for reordering that shortlist, not deployable results.

## arguana

1406 test queries, 8674 documents. Candidate count: 500.

| Retriever | Method | vs frozen MiniLM |
|---|---|---:|
| bm25 | bm25 | -8.12 [-10.23, -6.01] |
| bm25 | rrf2 | +1.63 [+0.08, +3.27] |


## Fit-only adaptive model

Validation pick: `context-0.3`.

| Dataset | Selected model vs fixed two-way fusion |
|---|---:|
| nfcorpus | +2.40 [+1.41, +3.33] |
| scifact | +3.85 [+2.21, +5.58] |
