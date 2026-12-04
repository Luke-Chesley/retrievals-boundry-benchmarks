# Semantic relevance, product-search pilot

Use [Amazon Science's public ESCI Shopping Queries Dataset](https://www.amazon.science/code-and-datasets/shopping-queries-dataset-a-large-scale-esci-benchmark-for-improving-product-search) instead of treating document retrieval as equivalent to product intent.
This pilot uses the U.S. small split and only product titles. Exact and
substitute are acceptable for the matching scenario; complements are
diagnosed separately as related but not what was asked for. This is an
explicit task definition, not a statement that complements are always
undesirable (they can be useful in a recommendation surface).

The main task is to re-rank the original judged product lists. Report
graded nDCG@10 and pairwise preference, in particular Exact/Substitute
vs Complement. Separately report complement/irrelevant pass rate at a
validation-calibrated target of 95% acceptable recall, alongside the
actual held-out recall. No unjudged product is silently called irrelevant.
The official test is never used to pick weights or thresholds. Training
and validation are split by normalized query text with an additional
train–test text-overlap purge. Products can recur, as in catalog search.

Compare BM25 and frozen E5 with direct edits to the existing E5 LayerNorm
gain and bias. Train on generic judged contrasts versus contrasts with
extra weight on confusing complements. Freeze the title index; no
adapter, added inference stage, internal logs, or workplace materials.

The fixed pilot sample contains 200 fit, 100 validation, and 250 test
queries, spanning 11,347 unique nonempty titles. The same sampled lists and
titles are used for all methods. This is a pilot, not a full ESCI benchmark
score or a substitute for policy/traffic validation. The public source
revision and parquet SHA-256 values are pinned in the code.

The separate transfer check applies the selected shopping edit unchanged
to NFCorpus and SciFact to detect cross-domain regressions. That does not
measure whether the *training method*, refit with domain-appropriate
contrast labels, would improve another semantic relevance application.
