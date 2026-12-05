"""Measure external head-order collateral for one actual low-weight MiniLM edit."""
import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bge_full_retail import unique_test
from run import raw_vectors, stable_top, top500, unit
from semantic_relevance import LABELS, normalized_query, sample
from token_two_sided_eligibility import esci_inputs
from verifier_cache import TOKENS, assets, run as rerank


def run(o):
    import onnx
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    design, titles, docs, _, _ = esci_inputs(o, cfg)
    other, _, _ = unique_test(o.cache, design)
    _, names, _, keys = sample(o.cache,512,96,256,test_offset=6750,return_ids=True)
    if names != titles:
        raise ValueError("Catalog product keys do not align to the index")
    root = Path(__file__).parent
    patch = json.loads((root/"esci-reranker-near-demote-dose-1.json").read_text())["dose_sweep"]["best_absolute_steps"][0]
    token, coordinate = patch["parameter"]
    delta = patch["stored_integer_step"]
    ranker, tok = assets(o.cache)
    rt = Tokenizer.from_file(str(tok))
    rt.no_truncation()
    reads = set()
    for start in range(0,len(titles),256):
        for j, row in enumerate(rt.encode_batch(titles[start:start+256],add_special_tokens=False)):
            if token in row.ids:
                reads.add(start+j)
    rt.enable_truncation(max_length=TOKENS,strategy="longest_first")
    probe = o.cache/"esci"/("reranker-external-query-vectors-"+hashlib.sha256(
        json.dumps([cfg["revision"],other],ensure_ascii=False).encode()).hexdigest()[:16]+".npy")
    if probe.is_file():
        mat = np.load(probe,allow_pickle=False)
    else:
        folder = o.cache/"models"/("e5-"+cfg["revision"][:8])
        et = Tokenizer.from_file(str(folder/"tokenizer.json"))
        et.enable_truncation(max_length=128)
        et.enable_padding(pad_id=et.token_to_id("[PAD]"),pad_token="[PAD]")
        mat = unit(raw_vectors(str(folder/"model.onnx"),et,cfg,other,o.threads))
    eligible = []
    for start in range(0,len(other),128):
        for s, order in zip(other[start:start+128],top500(mat[start:start+128] @ docs.T)):
            candidates = [(j,int(i)) for j,i in enumerate(order) if i in reads]
            if not candidates:
                continue
            pairs = [(s,titles[i]) for _,i in candidates]
            isolated = tuple(j for (j,_),row in zip(candidates,rt.encode_batch(pairs)) if token in row.ids)
            if isolated:
                eligible.append((s,order,isolated))
    eligible.sort(key=lambda x: hashlib.sha256(("head-reader-audit:"+normalized_query(x[0])).encode()).digest())
    picked = eligible[:o.max_queries]
    judged = defaultdict(dict)
    want = {normalized_query(s) for s,_,_ in picked}
    tbl = pq.read_table(o.cache/"esci"/"examples.parquet",columns=["query","product_id","esci_label"],
                        filters=[("product_locale","=","us"),("small_version","=",1),("split","=","test")])
    catalog = {key:i for i,key in enumerate(keys)}
    for query,pid,label in zip(*(c.to_pylist() for c in tbl.columns)):
        k=normalized_query(query)
        if k in want and pid in catalog:
            g = judged[k]
            c = catalog[pid]
            g[c] = max(g.get(c,-1), LABELS[label])

    info = Counter()
    case_stats = []
    model = onnx.load(str(ranker))
    name = "bert.embeddings.word_embeddings.weight_quantized"
    w = next(x for x in model.graph.initializer if x.name == name)
    arr = onnx.numpy_helper.to_array(w).copy()
    arr[token,coordinate] = int(arr[token,coordinate]) + delta
    w.CopyFrom(onnx.numpy_helper.from_array(arr,name))
    with tempfile.TemporaryDirectory(dir=o.cache) as t:
        updated = Path(t)/"edited.onnx"
        onnx.save(model,str(updated))
        for num,(query,order,isolated) in enumerate(picked,1):
            pairs = [(query,titles[j]) for j in order]
            before,_ = rerank(pairs,ranker,tok,o.threads,want_hidden=False,isolate_indices=isolated)
            # Re-run only readers: after both graphs use the same isolated
            # e.g. singleton route, the other batches cannot read this row.
            after = before.copy()
            # Emit one pair per physical batch rather than mixing the readers.
            for j in isolated:
                score,_ = rerank([pairs[j]],updated,tok,o.threads,want_hidden=False)
                after[j] = score[0]
            old = stable_top(before,10)
            new = stable_top(after,10)
            labels = judged[normalized_query(query)]
            g0 = Counter(labels.get(int(order[j]),-1) for j in old)
            g1 = Counter(labels.get(int(order[j]),-1) for j in new)
            counts = {"ordered_head_changes":int(np.any(old!=new)),
                      "head_membership_changes":int(set(old)!=set(new)),
                      "target_reader_head_before":sum(int(j in old) for j in isolated),
                      "target_reader_head_after":sum(int(j in new) for j in isolated),
                      "judged_top10_before":10-g0[-1],"judged_top10_after":10-g1[-1],
                      "known_exact_top10_before":g0[3],"known_exact_top10_after":g1[3],
                      "known_irrelevant_top10_before":g0[0],"known_irrelevant_top10_after":g1[0]}
            info.update(counts)
            case_stats.append(counts)
            if num % 10 == 0:
                print(f"Replayed {num}/{len(picked)} eligible lists",flush=True)

    out = {"external_queries":len(other),"eligible_lists":len(eligible),"audited_lists":len(picked),
           "selection":"First deterministic hash-sorted exposed external lists; no judged outcomes used to choose them",
           "parameter":[token,coordinate],"stored_integer_step":delta,
           "scope":"Matched selective routing with true edited scores for token readers. The remaining scores come from batches that cannot read the edited row. ESCI judgments are partial; unjudged items are not called irrelevant.",
           "totals":dict(info),"cases":case_stats}
    p = o.out
    p.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="cases"}),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-reranker-document-replica-head-audit.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--max-queries",type=int,default=119)
    run(p.parse_args())
