"""Apply a fixed one-byte repair protocol across prespecified WANDS errors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np

from reranker_token_edit import BYTE, SCALE, instrument
from run import stable_top
from verifier_cache import TOKENS, assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def main(o):
    import onnx
    from onnx import numpy_helper
    import onnxruntime as ort
    from tokenizers import Tokenizer

    if o.esci:
        from run import raw_vectors, unit
        from token_two_sided_eligibility import esci_inputs

        o.model="e5"
        cfg=json.loads(Path("models.json").read_text())["e5"]
        q,titles,docs,truth,groups=esci_inputs(o,cfg)
        indices=sorted(groups["test"])
        folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
        query_tk=Tokenizer.from_file(str(folder/"tokenizer.json"))
        query_tk.enable_truncation(max_length=128)
        query_tk.enable_padding(pad_id=query_tk.token_to_id("[PAD]"),pad_token="[PAD]")
        query=unit(raw_vectors(str(folder/"model.onnx"),query_tk,cfg,[q[i] for i in indices],o.threads))
    else:
        q, titles, _, truth, _, _ = data(o.cache)
        v, docs = wands_embeddings(o.cache, q, titles, o.threads)
        indices = [i for i, s in enumerate(q) if held_out(s)]
        query=v[indices]
    model, tokenizer = assets(o.cache)
    tk = Tokenizer.from_file(str(tokenizer))
    tk.enable_truncation(max_length=TOKENS, strategy="longest_first")
    source = onnx.load(str(model))
    params = {p.name:numpy_helper.to_array(p) for p in source.graph.initializer if p.name in (BYTE,SCALE)}
    table, scale = params[BYTE], float(params[SCALE].item())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = o.threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(instrument(source,table.shape[1]).SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    inputs = {v.name for v in session.get_inputs()}
    head = Counter()
    cases = []
    for i, first in zip(indices, query @ docs.T):
        order = stable_top(first, 500)
        if not any(truth[i].get(int(j)) == 0 for j in order[:10]):
            continue
        head["enriched_queries"] += 1
        pairs = [(q[i], titles[j]) for j in order]
        scores, _ = rerank(pairs, model, tokenizer, o.threads, want_hidden=False)
        top = stable_top(scores,11)
        wrong = [int(p) for p in top[:10] if truth[i].get(int(order[p])) == 0]
        if not wrong:
            continue
        head["has_judged_irrelevant"] += 1
        at = wrong[-1]
        if float(scores[at]-scores[top[10]]) > .30:
            continue
        head["within_prespecified_gap"] += 1
        encodings = tk.encode_batch(pairs)
        tokens = [set(x.ids) for x in encodings]
        standalone = set(tk.encode(q[i]).ids)
        readers = Counter(t for p, ids in enumerate(tokens) if p != at for t in ids)
        candidate_rows = sorted(t for t in tokens[at]-standalone if not readers[t])[:2]
        if o.pair_keyed:
            if candidate_rows:
                continue
            candidate_rows = sorted(tokens[at]-standalone,key=lambda t:(readers[t],t))[:2]
            if not candidate_rows:
                head["no_title_only_row_even_with_key"] += 1
                continue
            head["shared_title_row_selected"] += 1
            matched = scores.copy()
            solo, _ = rerank([pairs[at]], model, tokenizer, o.threads, want_hidden=False)
        else:
            if not candidate_rows:
                continue
            head["has_exclusive_title_row"] += 1
            matched, _ = rerank(pairs, model, tokenizer, o.threads, want_hidden=False,isolate_indices=(at,))
        placed = stable_top(matched,len(matched))
        before = int(np.flatnonzero(placed==at)[0])+1
        case = {"original_rank":int(np.flatnonzero(top==at)[0])+1,"matched_rank":before,
                "candidate_rows":candidate_rows,"physical":[]}
        if o.pair_keyed:
            case["row_readers_other_than_target"]=[readers[t] for t in candidate_rows]
        cases.append(case)
        if before > 10:
            head["routing_alone_already_demotes"] += 1
            continue
        head["tested_weight_search"] += 1
        kth = float(matched[placed[10]])
        raw = tk.encode(*pairs[at])
        ids = np.array([raw.ids],np.int64)
        delta = np.zeros((1, ids.shape[1], table.shape[1]),np.float32)
        given = {"input_ids":ids,"attention_mask":np.asarray([raw.attention_mask],np.int64),
                 "token_type_ids":np.asarray([raw.type_ids],np.int64),"word_byte_delta":delta}
        feed = {k:v for k,v in given.items() if k in inputs}
        offset = float(matched[at])-float(session.run(["logits"],feed)[0].reshape(-1)[0]) if o.pair_keyed else 0
        proposals = []
        for magnitude in (1,8):
            for row in candidate_rows:
                loc = np.flatnonzero(ids[0]==row)
                for col in range(table.shape[1]):
                    for step in (-magnitude,magnitude):
                        if not 0 <= int(table[row,col])+step <=255:
                            continue
                        delta[0,loc,col]=np.float32(scale*step)
                        y=float(session.run(["logits"],feed)[0].reshape(-1)[0])+offset
                        delta[0,loc,col]=0.
                        if kth>y:
                            proposals.append((magnitude,-(kth-y),row,col,step))
            if proposals:
                break
        repaired = False
        for magnitude, margin, row, col, step in sorted(proposals)[:2]:
            with tempfile.TemporaryDirectory(dir=o.cache) as folder:
                net=onnx.ModelProto()
                net.CopyFrom(source)
                tensor=next(x for x in net.graph.initializer if x.name==BYTE)
                w=table.copy()
                w[row,col]=int(w[row,col])+step
                tensor.CopyFrom(numpy_helper.from_array(w,BYTE))
                cp=Path(folder)/"edited.onnx"
                onnx.save(net,str(cp))
                if o.pair_keyed:
                    edited,_=rerank([pairs[at]],cp,tokenizer,o.threads,want_hidden=False)
                    post=matched.copy()
                    post[at]=np.float32(float(matched[at])+float(edited[0])-float(solo[0]))
                else:
                    post,_=rerank(pairs,cp,tokenizer,o.threads,want_hidden=False,isolate_indices=(at,))
            after=int(np.flatnonzero(stable_top(post,500)==at)[0])+1
            other=int(np.count_nonzero(np.delete(post!=matched,at)))
            case["physical"].append({"parameter":[row,col],"stored_step":step,"after":after,
                                     "other_scores_changed":other,"screened_margin":-margin})
            repaired |= after>10 and other==0
        if repaired:
            head["physically_repaired_with_zero_collateral"] += 1
        print(f"Weight searches replayed: {head['tested_weight_search']}",flush=True)

    out={"heldout_queries":len(indices),"counts":dict(head),"cases":cases,
         "scope":"WANDS E5 enriched held-out cohort. Baseline target: lowest-ranked known irrelevant in MiniLM head, at most 0.30 logits above #11. Up to two smallest target-only title rows. Exhaustive signed ±1 then ±8, target singleton and matched full-list cutoff, physical top-two replay."}
    if o.pair_keyed:
        out["scope"]="Same WANDS enrichment and 0.30 gap rule, limited to cases with no exclusive row. Choose up to two least-read title-only rows, signed ±1 then ±8, physically compute a singleton score delta and apply only to the known pair against original standard-batch scores. Other scores are preserved by routing, not by a globally isolated weight."
    if o.esci:
        out["scope"]=out["scope"].replace("WANDS","ESCI (official-test slice with fixed sampled catalog)")
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(head),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-batch-repair.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--pair-keyed",action="store_true")
    p.add_argument("--esci",action="store_true")
    main(p.parse_args())
