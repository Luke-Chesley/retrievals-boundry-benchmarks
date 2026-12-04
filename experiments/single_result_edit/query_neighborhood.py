"""Compare exact routing and similarity routing on authored reformulations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ffn_weight import one_weight
from run import PARAM, drift, make_target, physical_beta, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def main(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    q,d=wands_embeddings(o.cache,Q,D,o.threads)
    fit=[i for i,s in enumerate(Q) if not held_out(s)]
    test=np.array([i for i,s in enumerate(Q) if held_out(s)])
    seq=sorted(fit,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())
    prior,i,item=make_target(q,d,seq[32:],R,501,520,set())
    t=Q[i]
    # Fixed intent-preserving surface rewrites, not licensed human relevance judgments.
    rewrite={"original":t,"capitalized":t.upper(),"polite_suffix":t+" please",
       "search_prefix":"find "+t,"shopping_prefix":"shopping for "+t,
       "need_prefix":"I need "+t,"quoted":f'"{t}"',"question":t+"?"}
    arg=[*rewrite.values(),*[Q[i] for i in test]]
    N=len(rewrite)
    after=np.arange(N,len(arg))
    cfg=json.loads(Path("models.json").read_text())["e5"]
    folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
    path=folder/"model.onnx"
    tk=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tk.enable_truncation(max_length=64);tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    base_q=unit(raw_vectors(str(path),tk,cfg,arg,o.threads))
    base=base_q@d.T
    base_top=top500(base)
    prox=base_q@base_q[0]
    exact=np.array([normalized_query(v)==normalized_query(t) for v in arg])
    outcome={"original_target_rank":prior,"generated_query_count":N,
             "example_cosine":{name:float(x) for name,x in zip(rewrite,prox[:N])},
             "base_rank":{name:rank(base[i],item) for i,name in enumerate(rewrite)},
             "edit_families":{}}
    folder=Path("experiments/single_result_edit")
    def load(n):
        return json.loads((folder/n).read_text())
    for family in ("beta","gamma","ffn"):
        m=onnx.load(str(path))
        if family=="ffn":
            z=load("ffn.json")["variants"]["guard_selected"]
            one_weight(m,z["ffn_unit"],z["output_channel"],z["changed_float"])
        else:
            z=load("gamma.json" if family=="gamma" else "results.json")["target_trials"][0]["policies"]["guard_selected"]
            physical_beta(m,z["beta_index"],z["delta"],PARAM if family=="beta" else PARAM.replace(".bias",".weight"))
        z=unit(raw_vectors(m.SerializeToString(),tk,cfg,arg,o.threads))@d.T
        out={}
        for label,applied in (("exact_normalized",exact),("cosine_.995",prox>=.995),
                    ("cosine_.98",prox>=.98),("cosine_.96",prox>=.96),("always",np.ones(len(arg),bool))):
            scores=np.where(applied[:,None],z,base)
            order=top500(scores)
            out[label]={"authored_target_rank":{n:rank(scores[i],item) for i,n in enumerate(rewrite)},
                      "authored_routed_count":int(applied[:N].sum()),"heldout_routed_count":int(applied[after].sum()),
                      "other_queries":drift(base,scores,base_top,order,after)}
        outcome["edit_families"][family]=out
        print(family,flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    dst=o.out.with_suffix(".partial.json");dst.write_text(json.dumps(outcome,separators=(",",":"),sort_keys=True)+"\n");dst.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/query-neighborhood.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
