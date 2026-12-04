"""Audit the successful finite-catalog int8 edit on independent new queries."""
import argparse
import json
from pathlib import Path
import numpy as np

from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import drift, physical_beta, raw_vectors, top500, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer
    W,D,_,_,_,_=data(o.cache)
    _,dv=wands_embeddings(o.cache,W,D,o.threads)
    d=scalar_quantize(dv)
    s=json.loads(Path("experiments/single_result_edit/quantized-plateau.json").read_text())["trials"]
    pick=next(x["methods"]["whole_cohort"] for x in s if x["methods"]["whole_cohort"].get("candidate_edits",0))
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"));tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    P,_,_=sample(o.cache,32,32,520,test_offset=1650)
    known={normalized_query(v) for v in W}
    queries=[s for s in P["test"]["titles"] if normalized_query(s) not in known][:500]
    q0=raw_vectors(str(ckpt),tk,cfg,queries,o.threads)
    m=onnx.load(str(ckpt));physical_beta(m,pick["beta_coordinate"],pick["beta_delta"])
    q1=raw_vectors(m.SerializeToString(),tk,cfg,queries,o.threads)
    a=codes(q0);b=codes(q1)
    s=unit(a.astype(np.float32))@d.T
    t=unit(b.astype(np.float32))@d.T
    ix=np.arange(len(queries))
    out={"novel_queries":len(ix),"query_code_vectors_bitwise_same":int(np.sum(np.all(a==b,axis=1))),
         "quantized_scoring":drift(s,t,top500(s),top500(t),ix),
         "scope":"Non-WANDS ESCI query strings scored against the same fixed WANDS index; no cross-task labels."}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/plateau-transfer.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
