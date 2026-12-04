"""Audit a rank-constrained patch on new query strings against the same index."""
import argparse
import json
from pathlib import Path
import numpy as np

from protected import actual_changed
from run import drift, raw_vectors, top500, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data, wands_embeddings


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,_,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    K={normalized_query(x) for x in Q}
    P,_,_=sample(o.cache,32,32,o.queries+30,test_offset=650)
    forward=[v for v in P["test"]["titles"] if normalized_query(v) not in K][:o.queries]
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    base=f/"model.onnx"
    tok=Tokenizer.from_file(str(f/"tokenizer.json"))
    tok.enable_truncation(max_length=64);tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    a=unit(raw_vectors(str(base),tok,cfg,forward,o.threads))@d.T
    at=top500(a);i=np.arange(len(a))
    out={"external_query_source":"ESCI US small; exclude exact-normalized queries contained in WANDS.",
         "external_query_count":len(i),"wands_index_size":len(D),
         "scope":"score and rank churn only; no cross-catalog relevance judgments used.","variants":{}}
    recipes={}
    for name,file,support in (("strict_96","protected-large-96.json","64"),
                              ("closed_initial","protected-whole-cohort.json","384")):
        x=Path("experiments/single_result_edit")/file
        recipes[name]=json.loads(x.read_text())["supports"][support]["indices_and_deltas"]
    final=Path("experiments/single_result_edit/float-guard.json")
    if final.exists():
        x=json.loads(final.read_text())
        if x.get("verified_all_tracked_rank_constraints"):
            recipes["closed_float_verified"]=x["indices_and_deltas"]
    for label,changes in recipes.items():
        m=onnx.load(str(base))
        j,v=np.asarray(changes).T
        actual_changed(m,j.astype(int),v)
        b=unit(raw_vectors(m.SerializeToString(),tok,cfg,forward,o.threads))@d.T
        out["variants"][label]=drift(a,b,at,top500(b),i)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/guard-transfer.json"))
    p.add_argument("--queries",type=int,default=256)
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
