# Direct weight lab: results

All numbers are changes from the frozen first-stage model in percentage points,
with paired 95% bootstrap intervals. Downstream is a fixed MiniLM probe,
not an online metric. NFCorpus and SciFact test sets are reused across rounds;
intervals are nominal and do not adjust for repeated experiments.

## Round 1: affine, residual, de-hubbing, and neuron edits

### BGE

132 recipes including controls.

- Set-quality pick: `dehub_bias_0.16`.
- Downstream pick: `affine_head_l1_48_2`.

| Recipe | Dataset | SetGain@500 | Recall@500 | First-stage nDCG@10 | MiniLM nDCG@10 |
|---|---|---:|---:|---:|---:|
| `dehub_bias_0.16` (set) | nfcorpus | +0.44 [-0.74, +1.61] | +0.48 [-0.70, +1.66] | +0.26 [-0.17, +0.67] | +0.04 [-0.09, +0.22] |
| `dehub_bias_0.16` (set) | scifact | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.35 [-1.32, +0.57] | -0.11 [-0.32, +0.00] |
| `affine_head_l1_48_2` (downstream) | nfcorpus | +0.76 [-0.01, +1.81] | +0.76 [-0.01, +1.79] | +0.28 [-0.10, +0.66] | +0.02 [-0.00, +0.05] |
| `affine_head_l1_48_2` (downstream) | scifact | -0.67 [-1.67, +0.00] | -0.67 [-1.67, +0.00] | -0.48 [-1.15, +0.14] | -0.10 [-0.29, +0.00] |
| `prior` | nfcorpus | +1.32 [+0.21, +2.59] | +1.42 [+0.33, +2.69] | -0.20 [-0.85, +0.42] | +0.12 [-0.03, +0.33] |
| `prior` | scifact | +1.00 [+0.00, +2.33] | +1.00 [+0.00, +2.33] | -0.56 [-1.96, +0.83] | +0.06 [-0.25, +0.42] |
| `prior_half` | nfcorpus | +0.97 [+0.23, +1.90] | +1.03 [+0.27, +1.97] | -0.09 [-0.53, +0.35] | +0.06 [-0.05, +0.23] |
| `prior_half` | scifact | +0.67 [+0.00, +1.67] | +0.67 [+0.00, +1.67] | +0.17 [-0.90, +1.29] | -0.11 [-0.32, +0.00] |
| `affine_boundary_l1_full_2` | nfcorpus | +1.00 [+0.29, +1.92] | +1.04 [+0.31, +1.95] | +0.20 [-0.08, +0.49] | +0.09 [-0.00, +0.26] |
| `affine_boundary_l1_full_2` | scifact | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.07 [-0.66, +0.83] | -0.10 [-0.29, +0.00] |
| `residual_boundary_0.25` | nfcorpus | +1.05 [-0.11, +2.36] | +1.11 [-0.07, +2.43] | -0.38 [-1.06, +0.28] | +0.13 [-0.01, +0.34] |
| `residual_boundary_0.25` | scifact | +0.67 [-0.67, +2.00] | +0.67 [-0.67, +2.00] | -0.25 [-1.63, +1.17] | -0.07 [-0.50, +0.36] |
| `neuron_blend_32_0.75` | nfcorpus | -0.43 [-1.18, +0.03] | -0.45 [-1.19, +0.01] | -0.04 [-0.19, +0.10] | -0.00 [-0.01, +0.00] |
| `neuron_blend_32_0.75` | scifact | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.05 [-0.61, +0.49] | +0.00 [+0.00, +0.00] |
| `ablate_blend_32` | nfcorpus | -0.47 [-1.26, +0.00] | -0.49 [-1.27, -0.01] | -0.06 [-0.24, +0.12] | +0.02 [-0.01, +0.09] |
| `ablate_blend_32` | scifact | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.04 [-0.46, +0.53] | +0.00 [+0.00, +0.00] |
| `variance_balance_0.4` | nfcorpus | -0.26 [-0.65, +0.07] | -0.19 [-0.59, +0.16] | -0.33 [-0.72, +0.08] | +0.08 [-0.01, +0.19] |
| `variance_balance_0.4` | scifact | +0.33 [+0.00, +1.00] | +0.33 [+0.00, +1.00] | -0.02 [-0.89, +0.84] | +0.00 [+0.00, +0.00] |

Selected recipes were written to actual query-model checkpoints
and checked by running the held-out queries through ONNX Runtime.

