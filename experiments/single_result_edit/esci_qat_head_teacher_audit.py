"""Check whether the graded boundary pairs used to fit a patch matter to the head."""
import argparse
import hashlib
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np

from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank
from weight_edit import forward_raw, model_info


def run(o):
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    cfg=json.loads(Path("models.json").read_text())[o.model]
    if o.dataset=="wands":
        if o.model=="minilm":
            raise ValueError("The WANDS weight trainer currently indexes E5 or BGE")
        from wands_transfer import data, held_out, normalized_query
        q,product,_,labels,_,_=data(o.cache)
        cached_q,d,truth=qat.fit_catalog(o,cfg)
        assert q==cached_q and truth==labels
        split=sorted((i for i,s in enumerate(q) if not held_out(s)),
                     key=lambda i:hashlib.sha256(("wands-qat:"+normalized_query(q[i])).encode()).digest())
        fit=np.asarray(split[32:])
    else:
        q,product,d,truth,groups=esci_inputs(o,cfg)
        fit=groups["fit"]
    folder=o.cache/"models"/(o.model+"-"+cfg["revision"][:8])
    lev=2**(o.bits-1)-1
    quant=qat.unit(qat.round_rows(d,lev))
    graph,_,(gamma,_)=model_info(folder/"model.onnx",allow_zero=True)
    del graph
    trace=bool(np.any(np.abs(gamma)<=1e-6))
    v=forward_raw(folder/"model.onnx",folder/"tokenizer.json",cfg,q,o.threads,return_normalized=trace)
    if trace:
        v=v[0]
    ranks=qat.score_ranks(v[fit],quant,lev,2000)
    weights,tokenizer=assets(o.cache)
    counts=Counter({k:0 for k in ("eligible_fit_queries","missed_exact_seen","head_admitted","known_exact_gain",
                                                "queries_with_a_positive_head_target","head_admitted_without_exact_gain")})
    outcomes=[]
    for i,head in zip(fit,ranks):
        truth_i=truth[i]
        miss=[int(j) for j in head[500:] if truth_i.get(int(j))==3][:12]
        weak=[int(j) for j in head[250:650] if 0<=truth_i.get(int(j),-1)<3][:24]
        if not miss or not weak:
            continue
        counts["eligible_fit_queries"]+=1
        counts["missed_exact_seen"]+=len(miss)
        old=list(map(int,head[:500]))
        # This is a teacher test within the fit set. IDs/queries are not published.
        ids=sorted(set(old)|set(miss))
        logits,_=rerank([(q[i],product[j]) for j in ids],weights,tokenizer,o.threads,want_hidden=False,
                        isolate_indices=range(len(ids)) if o.singleton else ())
        by_doc=dict(zip(ids,map(float,logits)))
        ref=sorted(old,key=lambda j:-by_doc[j])[:10]
        base=sum(truth_i.get(j)==3 for j in ref)
        eligible=[]
        for j in miss:
            listed=sorted(old[:-1]+[j],key=lambda k:-by_doc[k])[:10]
            if j not in listed:
                continue
            gain=sum(truth_i.get(k)==3 for k in listed)-base
            counts["head_admitted"]+=1
            counts["known_exact_gain"]+=gain>0
            counts["head_admitted_without_exact_gain"]+=gain<=0
            if gain>0:
                eligible.append(int(np.flatnonzero(head==j)[0])+1)
        if eligible:
            counts["queries_with_a_positive_head_target"]+=1
        outcomes.append({"exact_misses":len(miss),"useful_original_ranks":eligible})
        if counts["eligible_fit_queries"]%8==0:
            print(f"Checked {counts['eligible_fit_queries']} training queries",flush=True)
    out={"scope":"Fit queries only. Mirror the candidate requirements used by the boundary-pair trainer, then replace the 500th retrieval item with each judged Exact miss and score all items once with a shared frozen cross-encoder map. Measures target scarcity, not performance on test queries.",
         "retriever":o.model,"index_bits":o.bits,"fit_queries":len(fit),
         **({"requested_split":{"fit":o.esci_fit,"validation":o.esci_val,"test":o.esci_test,"offset":o.esci_offset}}
            if o.dataset=="esci" else {"dataset":"wands"}),
         "cross_encoder_batching":"singleton" if o.singleton else "shared length-sorted batches",
         "counts":dict(counts),"cases":outcomes}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out["counts"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",choices=("e5","bge","minilm"),default="minilm")
    p.add_argument("--dataset",choices=("esci","wands"),default="esci")
    p.add_argument("--bits",choices=(6,8,10),type=int,default=8)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--esci-fit",type=int,default=512)
    p.add_argument("--esci-val",type=int,default=96)
    p.add_argument("--esci-test",type=int,default=256)
    p.add_argument("--esci-offset",type=int,default=6750)
    p.add_argument("--singleton",action="store_true")
    run(p.parse_args())
