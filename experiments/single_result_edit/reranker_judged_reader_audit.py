"""Test a selected single reranker byte on labeled out-of-catalog ESCI readers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from bge_full_retail import unique_test
from semantic_relevance import normalized_query, sample
from verifier_cache import TOKENS, assets


def run(o):
    import onnx
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    import verifier_cache

    design,titles,_,design_ids=sample(o.cache,512,96,256,test_offset=6750,return_ids=True)
    design_q=[q for group in design.values() for q in group["titles"]]
    fresh,_,_=unique_test(o.cache,design_q)
    permitted=set(map(normalized_query,fresh))
    in_catalog=set(design_ids)
    r=Path(__file__).parent
    patch=json.loads((r/"esci-reranker-near-demote-dose-1.json").read_text())["dose_sweep"]["best_absolute_steps"][0]
    token,col=patch["parameter"]
    step=patch["stored_integer_step"]
    examples=pq.read_table(o.cache/"esci"/"examples.parquet",columns=["query","product_id","esci_label"],
                           filters=[("product_locale","=","us"),("small_version","=",1),("split","=","test")])
    candidates={}
    for q,d,y in zip(*(c.to_pylist() for c in examples.columns)):
        k=normalized_query(q)
        if d in in_catalog or k not in permitted:
            continue
        entry=candidates.setdefault((k,d),[q,set()])
        entry[1].add(y)
    product_ids=sorted({d for _,d in candidates})
    products=pq.read_table(o.cache/"esci"/"products.parquet",columns=["product_id","product_title"],
                           filters=[("product_locale","=","us")])
    products=products.filter(pc.is_in(products["product_id"],value_set=pa.array(product_ids)))
    titles={d:re.sub(r"\s+"," ",str(t)).strip() for d,t in zip(*(c.to_pylist() for c in products.columns)) if t}
    model,tok=assets(o.cache)
    tokenizer=Tokenizer.from_file(str(tok))
    tokenizer.no_truncation()
    readers={}
    things=sorted(titles.items())
    for i in range(0,len(things),256):
        chunk=things[i:i+256]
        tokens=tokenizer.encode_batch([t for _,t in chunk],add_special_tokens=False)
        readers.update((d,t) for (d,t),x in zip(chunk,tokens) if token in x.ids)
    tokenizer.enable_truncation(max_length=TOKENS,strategy="longest_first")
    cases=[]
    conflicts=0
    for (k,d),(q,ys) in sorted(candidates.items()):
        if d not in readers:
            continue
        if len(ys)>1:
            conflicts+=1
            continue
        t=readers[d]
        if token in tokenizer.encode(q,t).ids:
            cases.append((q,t,next(iter(ys))))
    out={"scope":"Official small US test, normalized non-design queries and products absent from the fitting catalog. Labels stay as published; conflicting labels excluded. Actual 96-token title-derived readers, singleton logits only, not full ranks.",
         "parameter":[token,col],"stored_integer_step":step,"distinct_external_query_pool":len(fresh),
         "out_of_catalog_titles_with_labels":len(titles),"titles_reading_row":len(readers),
         "annotated_pair_readers":len(cases),"conflicting_label_pairs_skipped":conflicts,
         "readers_by_label":dict(Counter(y for _,_,y in cases)),
         "external_judged_score_changes_by_label":{}}
    if cases:
        m=onnx.load(str(model))
        key="bert.embeddings.word_embeddings.weight_quantized"
        w=next(x for x in m.graph.initializer if x.name==key)
        v=onnx.numpy_helper.to_array(w).copy()
        v[token,col]=int(v[token,col])+step
        w.CopyFrom(onnx.numpy_helper.from_array(v,key))
        pairs=[(q,t) for q,t,_ in cases]
        with tempfile.TemporaryDirectory(dir=o.cache) as temp:
            other=Path(temp)/"edited.onnx"
            onnx.save(m,str(other))
            save=verifier_cache.BATCH
            verifier_cache.BATCH=1
            try:
                b,_=verifier_cache.run(pairs,model,tok,o.threads,want_hidden=False)
                a,_=verifier_cache.run(pairs,other,tok,o.threads,want_hidden=False)
            finally:
                verifier_cache.BATCH=save
        d=a-b
        for y in sorted({v for _,_,v in cases}):
            x=d[[v==y for _,_,v in cases]]
            out["external_judged_score_changes_by_label"][y]={"pairs":len(x),"mean_delta":float(x.mean()),
                   "lower":int(np.count_nonzero(x<0)),"higher":int(np.count_nonzero(x>0)),
                   "unchanged":int(np.count_nonzero(x==0)),"min":float(x.min()),"max":float(x.max())}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/esci-reranker-judged-reader-audit.json"))
    run(p.parse_args())
