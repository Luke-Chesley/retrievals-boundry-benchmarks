# Shopping-intent verifier: jointly read the query and title

The [ESCI embedding pilot](../semantic_relevance/PROGRESS.md) showed
why a global retrieval threshold lets through complements. This round
freezes the document index and trains the existing classifier of a
public MS MARCO MiniLM-L6 cross-encoder on judged product intent. The
query and product title attend to each other. Train on official
training queries, calibrate separately, and test on a deterministic
official-test slice disjoint from the earlier 250-query pilot.

A single threshold must target retention of **both** exacts and
substitutes on validation. Report the actual two test retentions,
complements and irrelevants passed, and matched-retention curves.
Matched test curves describe separation only; they are not a source of
deployment thresholds. Compare raw embedding cosine, the pretrained
cross-encoder, and heads trained with complement upweighting. All
results use the same judged pairs; no implicit negatives, added
candidate count, production data, or claims about traffic/fill.

A separate synthetic stress test uses contrast sets with part numbers,
sizes, and document versions. Each exact match has both a minimal
attribute change and a same-topic non-answer. It is reported apart from
the public judgments: it can catch a failure mode, but cannot estimate
accuracy in a real support or documentation corpus.

There is also a separate diagnostic with a linear four-way ESCI classifier
on the same frozen joint features, summing the exact and substitute
probabilities for the filter. It is tested with the same calibration and
is not represented as an edit of the existing scalar head.
