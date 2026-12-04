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

## Separate ranking and filtering

The first cross-encoder-only pass showed a large ranking cost when the
existing classifier was optimized only to reject complements. Therefore
the main comparison also includes a conservative interpolation of the
original and trained scalar heads. Choose its strength on the existing
validation queries using a 0.5-point judged nDCG@10 guardrail; include the
unchanged cross-encoder as a valid choice. This is an exploratory
follow-on to the ranking failure, not an independent replication. The
main edited gate is replayed through its physical ONNX checkpoint on all
test pairs. Interpolation diagnostics use the verified dynamic
quantization replay, confirmed on 96 real test pairs if a blend is used.

## Results on the disjoint ESCI test

400 held-out queries, 7,875 judged query–title pairs. A single threshold
per method was set on validation to retain at least 95% of both exacts
and substitutes. The table shows actual **test** performance:

| Method | Exact kept | Substitute kept | Complements passed | Irrelevants passed | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Frozen E5 cosine | 95.37% | 95.46% | 97.59% | 83.88% | 76.86% |
| Pretrained MiniLM cross-encoder | 94.67% | 95.87% | 95.98% | 83.67% | 76.75% |
| Complement-trained scalar head | 93.81% | 95.98% | 89.81% | 84.38% | 68.41% |
| Conservative 15% head interpolation | 94.58% | 95.83% | 95.17% | 82.90% | 76.74% |

At a *descriptive* threshold sweep on test with both classes at or above
95% retention, complement pass-through was **96.78% E5, 96.25%
pretrained MiniLM, and 92.49% with its trained scalar head**. This
separation gain is real in this sample, but small relative to how many
wrong-but-related candidates still pass. The conservative blend matched
the pretrained MiniLM's 96.25% in this comparison. The four-way classifier
was not a better gate here. Full rates, intervals, and the selected
recipe are in [results.json](results.json).

The large weight edit passes fewer complements, but ranks exacts and
substitutes worse: judged nDCG@10 falls **8.34 points** against pretrained
MiniLM. In a deliberately simple synthetic smoke test, pretrained MiniLM
ranked the correct version above the wrong one in 32/32 shopping and
32/32 support cases; the edited head dropped to 26/32 and 23/32. This is
not a real-world transfer estimate; it is a warning that the gate edit
can weaken attribute matching. See [the challenge](challenge.json).

The strongest next test is to keep the original ranker and explicitly
verify required attributes for uncertain candidates. Train on or judge
minimal mismatches (e.g. compatible versus incompatible versions), not
only incidental examples of complements. Revalidate exact/substitute
retention on the real candidate mix before using a gate.
