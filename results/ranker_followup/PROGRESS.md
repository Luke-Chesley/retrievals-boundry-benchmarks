# Ranker-aware retrieval follow-up

The [direct weight lab](../weight_lab/PROGRESS.md) improved judged top-500
candidate quality, but not the fixed MiniLM downstream ranking. This follow-up
isolates three possibilities in parallel:

1. **Measure the ceiling.** Allow label-aware swaps from baseline ranks 501–2,000
   into the 500-document set and ask how much fixed MiniLM can gain. This is a
   hindsight bound, not a deployable system.
2. **Train for downstream-useful swaps.** Edit E5's existing LayerNorm weights
   using evidence about what the next ranker would surface or lose rather than
   treating all top-500 crossings alike.
3. **Protect already-good queries.** Train with an explicit first-stage top-10
   gap anchor, not only a broad distribution anchor. Compare to a matched
   objective without this protection.

No changes to document weights, query-time model architecture, or candidate
budget. Supervised recipes use fit/validation only for selection; NFCorpus and
SciFact test data are reused for diagnosis, not independent replication.
The previously started untouched FiQA transfer is a separate experiment.

## Why the original gain did not reach MiniLM

The original distilled E5 checkpoint changed the 500-document set on all
323 NFCorpus test queries. It added 551 judged-positive query/document
pairs (and removed 451), but **only one of those 551 new positive candidates
made MiniLM's final top 10**. On SciFact, none of the four new judged
positives made the final top 10. These are visibility counts, not a causal
credit assignment for any individual nDCG change. See [the audit](visibility.json).

## 1. Perfect swaps reveal a small ceiling if the first 250 are protected

At fixed 500 candidates, the exact hindsight search maximized MiniLM nDCG@10
with at most 10, 25, or 50 swaps from retrieval ranks 501–2,000 into positions
251–500. All three budgets reached the same measured ceiling:

| Dataset | BGE ceiling | E5 ceiling |
|---|---:|---:|
| NFCorpus | +0.77 pp | +0.46 pp |
| SciFact | +0.08 pp | +0.50 pp |

On NFCorpus, simply replacing low-grade tail items with high-grade items
improved SetGain@500 by 30.51 pp (BGE) and 31.95 pp (E5), but moved MiniLM
nDCG@10 only +0.15 and +0.16 pp.

There is more headroom in ranking the *existing* 500. A label-perfect
ranker over that set would add 34–45 pp across the four model/dataset pairs.
Unrestricted swaps can also show a large hindsight improvement (20–23 pp
at 25 swaps) by deleting documents MiniLM would put high, allowing existing
good candidates to surface. That is a different intervention from improving
the candidate tail, and access to the test labels makes neither an expected
deployable gain. See [all oracle controls and intervals](oracle.json).
