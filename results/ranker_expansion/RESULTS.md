# Expanded ranking results

Entries are paired changes in nDCG@10 percentage points and nominal 95% bootstrap intervals.
ArguAna is new to this series; NFCorpus and SciFact are reused. No selection used test labels.

## nfcorpus

323 test queries, 3633 documents. Candidate count: 500.

| Retriever | Method | vs frozen MiniLM |
|---|---|---:|
| e5 | retrieval | +0.44 [-1.09, +2.07] |
| e5 | bm25 | +0.03 [-1.97, +2.10] |
| e5 | rrf2 | +1.40 [+0.11, +2.84] |
| e5 | rrf3 | +1.73 [+0.41, +3.16] |
| e5 | learned_fusion | +3.80 [+2.44, +5.25] |

- e5 learned fusion vs fixed two-way fusion: +2.40 [+1.41, +3.33].

### Cross-encoder (e5, 256 hash-selected test queries)

| Method | vs fixed two-way fusion | vs learned fusion |
|---|---:|---:|
| minilm | -0.96 [-2.59, +0.64] | n/a |
| learned_fusion | +2.70 [+1.54, +3.95] | n/a |
| ce10 | +1.07 [+0.14, +1.97] | -1.63 [-3.08, -0.30] |
| ce_rrf10 | +0.49 [+0.12, +0.90] | -2.21 [-3.50, -1.02] |
| label_oracle10 | +6.71 [+5.59, +7.86] | +4.01 [+2.44, +5.62] |
| ce20 | +1.84 [+0.58, +3.08] | -0.85 [-2.25, +0.51] |
| ce_rrf20 | +1.30 [+0.68, +1.95] | -1.40 [-2.60, -0.27] |
| label_oracle20 | +15.80 [+13.84, +17.92] | +13.10 [+11.22, +15.08] |
| ce40 | +1.81 [+0.46, +3.09] | -0.89 [-2.18, +0.40] |
| ce_rrf40 | +1.48 [+0.78, +2.21] | -1.22 [-2.38, -0.13] |
| label_oracle40 | +22.69 [+20.26, +25.15] | +20.00 [+17.77, +22.29] |

Label oracle rows are hindsight ceilings for reordering that shortlist, not deployable results.

## scifact

300 test queries, 5183 documents. Candidate count: 500.

| Retriever | Method | vs frozen MiniLM |
|---|---|---:|
| e5 | retrieval | -0.61 [-3.32, +2.18] |
| e5 | bm25 | +3.87 [-0.27, +8.00] |
| e5 | rrf2 | +5.18 [+2.43, +7.86] |
| e5 | rrf3 | +5.87 [+3.35, +8.44] |
| e5 | learned_fusion | +9.03 [+6.37, +11.91] |

- e5 learned fusion vs fixed two-way fusion: +3.85 [+2.21, +5.58].

### Cross-encoder (e5, 256 hash-selected test queries)

| Method | vs fixed two-way fusion | vs learned fusion |
|---|---:|---:|
| minilm | -4.94 [-8.07, -1.83] | n/a |
| learned_fusion | +3.89 [+1.97, +5.87] | n/a |
| ce10 | -1.31 [-3.81, +1.31] | -5.21 [-7.94, -2.49] |
| ce_rrf10 | +0.48 [-1.12, +2.22] | -3.41 [-5.61, -1.18] |
| label_oracle10 | +13.67 [+11.13, +16.33] | +9.78 [+6.79, +12.88] |
| ce20 | -1.33 [-4.44, +1.91] | -5.22 [-8.41, -2.08] |
| ce_rrf20 | +0.79 [-1.09, +2.79] | -3.10 [-5.40, -0.78] |
| label_oracle20 | +19.33 [+16.02, +22.99] | +15.44 [+12.18, +18.92] |
| ce40 | -1.89 [-5.21, +1.51] | -5.78 [-9.06, -2.59] |
| ce_rrf40 | +0.84 [-1.27, +2.96] | -3.05 [-5.48, -0.67] |
| label_oracle40 | +24.61 [+20.69, +28.94] | +20.72 [+17.20, +24.50] |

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
