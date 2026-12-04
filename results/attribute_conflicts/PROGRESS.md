# Attribute conflicts: small filtering gain, no deployment recommendation

Can we separate ordering from product-intent checks rather than rewriting an entire semantic scoring model? On the same 400-query [ESCI](https://github.com/amazon-science/esci-data) verifier cohort (7,875 judged pairs), a simple accessory relation caught some complements without the ranking damage of the trained scalar verifier. Typed size/capacity/model-generation comparisons fired too rarely and on too many accepted items to justify a veto. This is a new method on the **previously reported** verifier cohort, not independent replication.

## Train-free rules, validation-selected policy

- **Typed conflicts** compare singleton explicit measurements of the same kind after unit normalization (and a small length tolerance) or singleton generations in the same model family. No inference from missing or ambiguous values. Dimensions and model suffixes are not covered.
- **Accessory relation** flags title phrases such as “case for” or “charger for” when the query does not contain an accessory term. This is deliberately simple; it does not parse bundles, negation, or the product's grammatical head.
- For each frozen scorer we tested each rule and their union: subtract 0.25, 0.5, 1, or 2 validation score standard deviations, or place flagged entries below every unflagged entry. Select the lowest validation complement admission under the usual separate 95% exact/substitute floors and a 0.25-point validation nDCG@10 tolerance; tie-break on irrelevant admission. Both models selected the accessory-only veto. The veto is implemented as a score floor, not a removal from judged rank evaluation. A production gate would keep original ranking scores and separately report post-gate recall and candidate coverage.

## Held-out test, using validation thresholds

| Scorer | Exact retained | Substitute retained | Complements passed | Irrelevants passed | Judged nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Frozen E5 cosine | 95.37% | 95.46% | 97.59% | 83.88% | 76.86 |
| E5 + accessory veto | 95.61% | 95.72% | 93.57% | 85.50% | 76.95 |
| Frozen MiniLM cross-encoder | 94.67% | 95.87% | 95.98% | 83.67% | 76.75 |
| MiniLM + accessory veto | 94.28% | 95.42% | 92.49% | 83.46% | 76.80 |

E5 complement admission fell **4.02 points** (paired query-bootstrap 95% interval −6.79 to −1.74), while irrelevant admission rose **1.62 points**. MiniLM complement admission fell **3.49 points** (−6.29 to −1.18), but exact and substitute retention declined; exact was already below the nominal test floor. Neither nDCG change clearly differs from zero. In the descriptive test-matched comparison at both retention floors ≥95%, E5 complement admission was 96.78% → 93.57%, and MiniLM 96.25% → 93.30%; both passed more irrelevant items at that matched point.

The accessory heuristic flagged 15 complements, 14 irrelevants, **20 exact and 14 substitutes**. Typed conflicts flagged just 15 pairs (1 complement, 3 irrelevant, 5 exact, 6 substitute). A single threshold can hide individual false blocks by admitting a different eligible item; the flagged legitimate pairs are not evidence of safety. These are judged lists rather than full-catalog retrieval; no CTR, fill, or effects on top-500 quality are measured. Reported intervals are descriptive, not adjusted across several variants.

## Reproduce and continue

From the repo root run `python attribute_conflicts.py --cache cache` with the same dependencies as the verifier. [Aggregate result](results.json) includes every variant, per-rule counts, thresholds, query-bootstrap comparisons and matched floors. The next replication is predeclared: keep the rules, validation cohort, and selection unchanged; use the next disjoint 400 ESCI test queries with `--offset 650 --out results/attribute_conflicts/fresh.json`. Then test a product-head-aware verifier and a separate natural dataset with human judgments; count both fewer complements and any change in irrelevant admission. Do not promote a rule that merely trades one error type for another.

## Disjoint 400-query replication

The unchanged validation rules selected the same accessory veto. On 8,309 new judged pairs, adding it to MiniLM reduced complement pass-through **96.50% → 92.18%** (−4.31 points, paired interval −8.49 to −0.86). Irrelevant admission was **88.62% → 88.39%**. Exact/substitute retention remained above 95% at **96.62% / 96.07%**, with a 0.11/0.40-point decline relative to frozen MiniLM. nDCG@10 changed +0.13 points (−0.13 to +0.43). At descriptive matched test retention, the complement gap remained 4.31 points and irrelevant admission rose slightly (+0.31 points). E5 saw a −3.23-point complement change (interval −7.69 to +0.59), but irrelevant pass-through increased 1.24 points and substitute recall remained below 95%. The typed conflict rule alone flagged 35 legitimate exact/substitute pairs and only 3 irrelevants (no complements). The strongest repeatable result is a modest reduction in complement admission when the simple rule sits beside MiniLM; the false-block risk and incomplete judged catalog still prevent a production recommendation. [Fresh aggregate results](fresh.json).
