# Semantic relevance, product-search pilot

For follow-on datasets and applications, see the [portable test protocol](TRANSFER_PROTOCOL.md).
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

Calibration is independent for every model, then frozen on test. Report
the actual acceptance rates for exacts and substitutes separately. This
exposes the tradeoff between rejecting wrong products and withholding
useful ones; offline retention is not a measurement of production fill,
CTR, or revenue. Confidence intervals for the acceptance metric resample
whole queries, not individual correlated query–product pairs.

In addition to the two pairwise rank objectives, the pilot trains a
pointwise gate objective against the same judgments. It learns a temporary
fit-set pivot, prioritizes retaining acceptable matches, and upweights
false positives from complements relative to irrelevant items. At
evaluation, its threshold is recalibrated exactly as for the other arms.
This separates shaping ranking differences from shaping scores used by a
single filter threshold.

## Score-calibration control

The fixed global cosine threshold is a deliberately weak filter baseline.
A separate, lightweight control tests a query-relative cosine score and a
fit-only logistic gate using cosine level/margins and simple title cues
(token overlap, size/version tokens, title length). It does not change the
document index, add a neural inference pass, or replace the ranking
objective. Choose it only on validation, then compare the same test-query
acceptances with query-bootstrap intervals. The list-relative features
need revalidation on a full candidate set before deployment, since the
original judged lists are smaller and curated.

## Test results: direct E5 edits

On 250 held-out judged lists (2,283 exact, 1,945 substitute, 239 complement,
802 irrelevant judgments), the selected complement-aware edit changed
768 existing LayerNorm values. It improved judged nDCG@10 by **+0.19
points** (paired 95% CI −0.37 to +0.72). At its separately calibrated
threshold, it passed **97.49%** of complements, exactly the same measured
rate as frozen E5 (paired difference interval −1.20 to +1.24 points).
Actual acceptable retention was **97.54%**, versus 97.61% frozen.
It improved preference over clearly irrelevant products (+1.18 points),
but not reliably over complements (+1.07, interval crosses zero).
A pointwise-gate-trained affine edit also did not reduce the complement
pass rate. See [the full pilot](pilot.json).

Applying the selected retail edit unchanged to NFCorpus and SciFact
did not yield a meaningful transferable gain. First-stage nDCG@10 moved
−0.43 and −0.59 points respectively, both inconclusive; downstream
changes were near zero. See [the stress test](transfer.json).

This supports separating a model used to retrieve broadly related items
from a verifier trained to tell whether an item actually satisfies the
intent. It does not say that all embedding changes are ineffective.

### Calibration control: the apparent gain mostly buys lower recall

The validation-selected query-relative logistic gate reduced complement
pass-through from **97.49% to 94.14%** and irrelevant pass-through from
90.77% to 78.68%. But acceptable retention fell from **97.61% to 94.73%**,
and substitute retention fell from 97.17% to 91.52%. That is not a
like-for-like improvement. In a descriptive test operating-curve sweep,
at approximately 95% acceptable recall, complement pass-through was
95.40% for raw cosine and 94.98% for the gate: only **0.42 points** apart.
The swept thresholds are diagnostics, not thresholds to ship. See
[gate-probe.json](gate-probe.json) for the fixed validation thresholds,
per-class outcomes, and uncertainty.

Next experiment: fit a small joint query–product verifier on explicit
matched vs related-but-wrong pairs. Compare it at fixed exact and
substitute retention, including slices for accessory traps and required
attributes. Then evaluate the protocol on a second application with
its own judgments before drawing a transfer claim.
