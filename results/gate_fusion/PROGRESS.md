# Gate-only fusion of frozen semantic scores

The prior semantic verifier sometimes passed fewer complements by passing more truly irrelevant items. This round explicitly prevents that in **validation** and keeps the frozen E5 **ordering** separate from admission.

On the familiar 400-query ESCI verifier cohort, the validation selector kept **E5 alone**. None of the learned alternatives, the equal normalized blend or frozen MiniLM met the validation guard limiting irrelevant admission to at most 0.25 points above E5. On test, the most permissive lexical/relative probes retained more positives but passed roughly 88–90% of irrelevants, versus 83.88% for E5. They did not produce enough separation to justify the tradeoff. Some filtered fewer items from the original E5 top ten, but that included bad items; this is not better serving quality. The selected result is a negative finding, not evidence that all combinations fail.

## Protocol

Fit on 320 ESCI queries, select/calibrate on 150 others. Candidate admission scores: frozen E5 or MiniLM, equal fit-standardized blend, or L2 logistic readouts of frozen absolute scores, within-list differences, token overlap, and explicit conflict features. No test labels set any threshold or choose any candidate. Validation minimizes complement admission at separate 95% Exact/Substitute floors, subject to the irrelevant admission guard. Report changed gate rates, paired bootstrap intervals, descriptive test-matched floors, and label-aware counts of which original top-ten slots would be dropped before refill. The lists contain only judged items and candidate profile features use the known list membership; a production rerun would need the actual candidate lists and would distinguish filtered, replaced, and unfilled slots.

Reproduce this familiar-cohort diagnostic with `python gate_fusion.py --cache cache --offset 250 --out results/gate_fusion/seen_cohort.json`. Next evaluate the identical candidate grid and frozen validation protocol with `--offset 650` on a disjoint cohort. [All variants](seen_cohort.json).

## Hard pairwise and intersected gates

The [pairwise experiment](pairwise-seen.json) learns an anchored score delta from same-query Exact/Substitute vs Complement/Irrelevant contrasts, with ordinary versus hard-edge sampling, complement weighting, and regularization. No learned candidate passes the fixed validation irrelevance guard. Aggressive complement-weighted hard mining can reduce matched-floor complement admission from 96.78% to 92.49% on the familiar cohort, but increases comparable irrelevant admission from **82.48% to 92.75%**. A lower complement count is not a win by itself.

The [intersection experiment](intersection-seen.json) trains separate joint-encoder classifiers for complements and irrelevants, then searches a predeclared grid of threshold intersections with the frozen cosine gate. No non-baseline intersection met all three validation constraints, so it also falls back to frozen E5. These are additional negative results under the same guard, not universal claims about pairwise or multi-stage gating.

On the disjoint 400-query ESCI replication, all three validation selectors again used the frozen E5 policy (same validation data by design). Its actual test Substitute recall was **94.44%**, Exact recall **95.59%**, complement admission **94.07%**, and irrelevant admission **84.21%**. The validation-protected negative result survived the sample change; hitting the validation targets does not ensure both test retention floors. Unselected methods are diagnostic only. [Fusion](fresh.json), [pairwise](pairwise-fresh.json), [intersection](intersection-fresh.json).
