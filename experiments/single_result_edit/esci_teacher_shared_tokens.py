"""Count opportunities for one embedding row to serve multiple fit queries."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np

from token_two_sided_eligibility import esci_inputs
from weight_edit import forward_raw, model_info


def run(o):
    from tokenizers import Tokenizer
    source=json.loads(o.audit.read_text())
    model=source["retriever"]
    cfg=json.loads(Path("models.json").read_text())[model]
    split=source.get("requested_split",{"fit":512,"validation":96,"test":256,"offset":6750})
    opts=argparse.Namespace(cache=o.cache,model=model,threads=o.threads,esci_fit=split["fit"],
                            esci_val=split["validation"],esci_test=split["test"],esci_offset=split["offset"])
    q,titles,d,truth,groups=esci_inputs(opts,cfg)
    fit=groups["fit"]
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    folder=o.cache/"models"/(model+"-"+cfg["revision"][:8])
    tokenizer=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    prefix=set(tokenizer.encode(cfg["query_prefix"]).ids)
    _,_,(gamma,_)=model_info(folder/"model.onnx",allow_zero=True)
    trace=bool(np.any(np.abs(gamma)<=1e-6))
    raw=forward_raw(folder/"model.onnx",folder/"tokenizer.json",cfg,q,o.threads,return_normalized=trace)
    if trace:
        raw=raw[0]
    lev=2**(source["index_bits"]-1)-1
    ranks=qat.score_ranks(raw[fit],qat.unit(qat.round_rows(d,lev)),lev,2000)
    positives=[]
    all_fit=[]
    docs=iter(source["cases"])
    for i,r in zip(fit,ranks):
        y=truth[i]
        missed=[j for j in r[500:] if y.get(int(j))==3][:12]
        weak=[j for j in r[250:650] if 0<=y.get(int(j),-1)<3][:24]
        if not missed or not weak:
            continue
        a=next(docs)
        assert a["exact_misses"]==len(missed)
        all_fit.append(int(i))
        if a["useful_original_ranks"]:
            positives.append(int(i))
    assert next(docs,None) is None
    query_rows=[set(rt.ids)-prefix for rt in tokenizer.encode_batch([cfg["query_prefix"]+s for s in q])]
    counts=Counter(t for row in query_rows for t in row)
    title_counts=Counter()
    for at in range(0,len(titles),256):
        for rt in tokenizer.encode_batch([cfg["doc_prefix"]+s for s in titles[at:at+256]]):
            title_counts.update(set(rt.ids)-prefix)
    selection={}
    for label,indices in (("all_boundary_fit",all_fit),("head_improving_fit",positives)):
        inside=Counter(t for j in indices for t in query_rows[j])
        sharing=[(t,k,counts[t]-k,title_counts[t]) for t,k in inside.items() if k>=2]
        sharing.sort(key=lambda a:(a[2],a[3],-a[1],a[0]))
        selection[label]={"fit_queries":len(indices),"rows_shared_by_two_or_more_fit_queries":len(sharing),
                          "shared_rows_unused_by_other_benchmark_queries":sum(a[2]==0 for a in sharing),
                          "shared_rows_unused_by_other_queries_and_titles":sum(a[2]==0 and a[3]==0 for a in sharing),
                          "least_exposed_rows":[dict(zip(("token_row","fit_query_readers","other_query_readers","indexed_title_readers"),r))
                                                for r in sharing[:10]]}
    out={"scope":"Pinned tokenizer row usage among distinct fit queries, all other sampled queries, and indexed titles. This is an eligibility census for sharing a word-table edit, not evidence a scalar can jointly fix the targets.",
         "source":o.audit.name,"queries":len(q),"titles":len(titles),"results":selection}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
