"""Separate collateral score/candidate churn from observed labeled relevance changes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from ffn_weight import one_weight
from run import PARAM, make_target, physical_beta, raw_vectors, top500, unit
from semantic_relevance import record
from wands_boundary import metrics
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8])
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=64);tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    ckpt=f/"model.onnx"
    q=unit(raw_vectors(str(ckpt),tk,cfg,Q,o.threads))
    frozen=q@d.T
    orig=top500(frozen)
    train=[i for i,x in enumerate(Q) if not held_out(x)]
    test=[i for i,x in enumerate(Q) if held_out(x)]
    qfit=sorted(train,key=lambda i:hashlib.sha256(("single-beta-guard:"+normalized_query(Q[i])).encode()).digest())[32:]
    held=np.asarray(test)
    qseen=set()
    tracks={}
    for a,b in ((501,520),(555,590),(700,850)):
        before,i,item=make_target(q,d,qfit,R,a,b,qseen)
        qseen.add(i);tracks[before]=(i,item)
    fields=("exact_recall500","partial_recall500","judgment_coverage","judged_irrelevant_count","unjudged_count")
    measure=lambda ranks,ids:dict(zip(fields,np.asarray([metrics(row,R[i]) for row,i in zip(ranks,ids)]).T))
    m0=measure(orig[held],held)
    def summarize(r):
        add=Counter();drop=Counter()
        label={3:"Exact",2:"Partial",0:"Irrelevant",-1:"Unjudged"}
        per_query_positive_drop=0
        for i,was,now in zip(held,orig[held],r[held]):
            newly=[label[R[i].get(d,-1)] for d in set(now)-set(was)]
            gone=[label[R[i].get(d,-1)] for d in set(was)-set(now)]
            add.update(newly);drop.update(gone)
            per_query_positive_drop+=gone.count("Exact")>newly.count("Exact")
        return {"added":dict(add),"dropped":dict(drop),
                "queries_losing_net_known_exact":per_query_positive_drop,
                "test_metrics":record(measure(r[held],held),m0)}
    reports={}
    folder=Path("experiments/single_result_edit")
    for family in ("beta","gamma"):
        path=folder/("gamma.json" if family=="gamma" else "results.json")
        for case in json.loads(path.read_text())["target_trials"]:
            r=case["original_rank"];c=case["policies"]["guard_selected"]
            m=onnx.load(str(ckpt))
            physical_beta(m,c["beta_index"],c["delta"],PARAM if family=="beta" else PARAM.replace(".bias",".weight"))
            rr=top500(unit(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))@d.T)
            reports[f"{family}:{r}"]=summarize(rr)
            print(family,r,flush=True)
    m=onnx.load(str(ckpt))
    case=json.loads((folder/"ffn.json").read_text())["variants"]["guard_selected"]
    one_weight(m,case["ffn_unit"],case["output_channel"],case["changed_float"])
    reports["ffn:504"]=summarize(top500(unit(raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads))@d.T))
    outcome={"heldout_queries":len(held),"uncertain_labels":"Unjudged is separate, never treated as Irrelevant.",
             "variants":reports}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(outcome,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/judgment-audit.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
