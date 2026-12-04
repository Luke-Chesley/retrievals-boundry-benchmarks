# What to transfer: a semantic-relevance test protocol

## Translate the labels, not the business

Define what satisfies the user's intent for each application. In shopping
search, a replacement item may be acceptable while an accessory is not.
In support search, a page for the wrong device version can discuss the
right topic but still not solve the problem. In documentation search, an
example for the wrong API or language is a comparable hard negative.
A recommendation task can use a different definition.

Construct three test types:
1. **Intent-preserving variation.** Paraphrases, reordered words, or
   abbreviations that retain the named entity and constraints. Verify that
   a paraphrase didn't remove a required attribute.
2. **Minimal intent changes.** A single version, compatibility, size, or
   other necessary qualifier makes an otherwise plausible item wrong.
   Use structured labels or independent judges, not model assumptions.
3. **Related but non-answering.** An accessory, companion document, or
   neighboring topic is close in embedding space but doesn't satisfy the
   request.

## Report both stages

- **Candidate retrieval:** Keep the corpus, index, and candidate budget
  fixed across arms. Score judged-positive recall at the real handoff
  point; report exact vs substitute separately. Don't label all unjudged
  candidates as wrong; consider pooling and judging new candidates.
- **Semantic filter:** At a validation-set operating point, report rate of
  passing wrong-but-related candidates, and how many valid candidates
  remain. On test, report actual retained recall, not the calibration
  target as though it were achieved. Always include counts and intervals.
- **Final ranking:** Report graded ranking metrics on the candidates the
  final ranker can actually see. Compare at equal candidate budget and
  document scoring cost. For ranking versus gating, keep a distinct
  objective for each so a better nDCG doesn't hide a worse filter.
- **Transfer:** Hold out domains or product groups when labels support
  those splits. Distinguish moving one learned checkpoint unchanged
  from refitting the same objective in a new domain. The second is the
  test of whether the method transfers.

Open labels measure judged relevance and offline retention. They do not
measure clicks, ad fill, conversion, or revenue. If a learner helps only
the pooled average, examine the required-attribute and exact-match slices
before treating that as usable improvement.
