"""Count candidate errors suitable for a local edit before inspecting any weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

from run import stable_top
from verifier_cache import TOKENS, assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def main(o):
    from tokenizers import Tokenizer

    q, titles, _, truth, _, _ = data(o.cache)
    query, doc = wands_embeddings(o.cache, q, titles, o.threads)
    indices = [i for i, s in enumerate(q) if held_out(s)]
    head = Counter()
    cases = []
    model, tokenizer = assets(o.cache)
    tk = Tokenizer.from_file(str(tokenizer))
    tk.enable_truncation(max_length=TOKENS, strategy="longest_first")
    for i, first in zip(indices, query[indices] @ doc.T):
        order = stable_top(first, 500)
        if not any(truth[i].get(int(j)) == 0 for j in order[:10]):
            continue
        pairs = [(q[i], titles[j]) for j in order]
        scores, _ = rerank(pairs, model, tokenizer, o.threads, want_hidden=False)
        top = stable_top(scores, 11)
        wrong = [int(p) for p in top[:10] if truth[i].get(int(order[p])) == 0]
        head["enriched_queries"] += 1
        if not wrong:
            continue
        at = wrong[-1]
        gap = float(scores[at] - scores[top[10]])
        for key in ("eligible_targets", "gap_le_0.10", "gap_le_0.30", "gap_le_1.00"):
            if key == "eligible_targets" or gap <= float(key[7:]):
                head[key] += 1
        tokens = [set(x.ids) for x in tk.encode_batch(pairs)]
        standalone = set(tk.encode(q[i]).ids)
        title_only = tokens[at] - standalone
        readers = Counter(t for p, ids in enumerate(tokens) if p != at for t in ids)
        count = sum(readers[t] == 0 for t in title_only)
        rank = next(j for j, v in enumerate(top, 1) if v == at)
        if count:
            head["targets_with_exclusive_title_row"] += 1
            for limit in (.10, .30, 1.00):
                if gap <= limit:
                    head[f"exclusive_gap_le_{limit:.2f}"] += 1
        cases.append({"rank":rank,"cutoff_gap":gap,"exclusive_title_rows":count,
                      "known_head_irrelevants":len(wrong)})
        if len(cases) % 10 == 0:
            print(f"Identified {len(cases)} eligible errors", flush=True)
    result = {"heldout_queries":len(indices), "counts":dict(head), "cases":cases,
              "scope":"Full E5 exact WANDS held-out cohort, enriched by a known irrelevant result in the E5 top ten. Lowest-ranked known irrelevant in the unedited MiniLM top ten is selected. Title token exposure under the physical 96-token budget. No edits are fit."}
    o.out.write_text(json.dumps(result, sort_keys=True, separators=(",",":"))+"\n")
    print(json.dumps(result["counts"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-opportunity.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
