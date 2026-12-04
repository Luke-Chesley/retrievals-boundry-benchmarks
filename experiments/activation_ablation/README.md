# What activates on a query–item pair, and what changes if it is removed?

A reproducible causal ablation track on the pinned public MiniLM-L6 cross-encoder, separate from the retrieval benchmarks. Use **activation traces** to propose a mechanism, then physically change the ONNX graph or quantized weights to test it. Large or class-correlated activations are not evidence that a component is necessary for or specific to semantic relevance.

## Results so far

**Final classifier weights.** Fit-only selection identified the 24 pooler channels with the largest absolute contributions to the average same-query acceptable-versus-complement contrast. That overlapped **23 of 24** with simply ranking static classifier weight magnitude. Setting those exact quantized entries to the original zero point changed held-out nDCG@10 by **+0.007 points** on 400 ESCI queries and did not change the complement pass rate. Same-size weight-band controls moved ranking by approximately +0.007 to +0.031 points. Physical ONNX replay on authored examples confirms the integer simulator. The observed signals are real, but this did not find distinctive, necessary classifier weights. [Per-mask data and six authored example traces](classifier.json).

**Block and sublayer bypass.** Remove a whole block's contribution using its original residual input, or remove only attention or FFN output from the residual addition while preserving normalization. In an initial 32-validation/32-test query pilot, skipping block 0, 2, or 5 changed nDCG@10 by −0.55, −0.72, and +0.59 points; all paired intervals include zero. Skipping block 5 attention reduced the synthetic correct-variant score margin from **3.62 to 1.93 logits** without changing any of the 16 ordering decisions. The pilot is too small to determine whether this is a model-wide effect or safe pruning. Bypassing is a functional deletion; it is not an artifact size, throughput, or energy benchmark. [Physical bypass results](structure.json).

**Activation patching.** On 64 authored minimal contrasts, replace only the per-pair CLS vector at layers 0, 2, or 5, leaving every other token state from the original forward pass. Self-patching reproduces the original logits with zero observed error. Swapping the correct and wrong variants' CLS at layers 0 or 2 did not flip any decisions; swapping at layer 5 flipped **64/64**, and unrelated-donor vectors also flipped **64/64**. The final scalar reads that vector, so this is a useful causal sanity check, **not** discovery of a relevance-specific circuit. Early CLS-only patches leave token-level evidence intact. [Patch results](patch.json).

## Reproduce

Use the repository's semantic verifier dependencies and run from the repo root:

```sh
python experiments/activation_ablation/run.py --cache cache --out experiments/activation_ablation/classifier.json
python experiments/activation_ablation/run.py --cache cache --mode structure --structure-queries 32 --out experiments/activation_ablation/structure.json
python experiments/activation_ablation/patch.py --cache cache
```

Layers are zero-indexed. No protected or employer data, real ESCI rows, model weights, or activation caches are checked into the repo. The visible examples are authored counterfactuals. Next: compare equal-size attention-head/FFN masks with static-norm and matched-random controls; replay effects on fresh queries and distinguish broad score degradation from changes specifically to complements and wrong variants.
