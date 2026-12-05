"""List the current known Exact head items for fit queries targeted by a teacher."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from esci_qat_head_teacher_audit import singleton_scorer
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets
from weight_edit import forward_raw, model_info


def run(o):
    guide=json.loads(o.audit.read_text())
    split=guide["requested_split"]
    model=guide["retriever"]
    cfg=json.loads(Path("models.json").read_text())[model]
    opts=argparse.Namespace(cache=o.cache,model=model,threads=o.threads,esci_fit=split["fit"],
                            esci_val=split["validation"],esci_test=split["test"],esci_offset=split["offset"])
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    q,titles,d,truth,groups=esci_inputs(opts,cfg)
    folder=o.cache/"models"/(model+"-"+cfg["revision"][:8])
    ckpt,tk=folder/"model.onnx",folder/"tokenizer.json"
    graph,_,(gamma,_)=model_info(ckpt,allow_zero=True)
    del graph
    trace=bool(np.any(np.abs(gamma)<=1e-6))
    raw=forward_raw(ckpt,tk,cfg,q,o.threads,return_normalized=trace)
    if trace:
        raw=raw[0]
    lev=2**(guide["index_bits"]-1)-1
    ordered=qat.score_ranks(raw[groups["fit"]],qat.unit(qat.round_rows(d,lev)),lev,2000)
    del d,raw
    scorer=singleton_scorer(*assets(o.cache),o.threads)
    cases=iter(guide["cases"])
    supported=protected=close=0
    for i,r in zip(groups["fit"],ordered):
        y=truth[i]
        missed=[int(j) for j in r[500:] if y.get(int(j))==3][:12]
        weaker=[j for j in r[250:650] if 0<=y.get(int(j),-1)<3][:24]
        if not missed or not weaker:
            continue
        case=next(cases)
        if case["exact_misses"]!=len(missed):
            raise ValueError("Input teacher does not match the fit ranks")
        case["protected_exact_original_ranks"]=[]
        if not case["useful_original_ranks"]:
            continue
        scores=[scorer(q[i],titles[j]) for j in r[:500]]
        indices=np.argsort(-np.asarray(scores),kind="stable")[:10]
        chosen=[int(j)+1 for j in indices if y.get(int(r[j]))==3]
        case["protected_exact_original_ranks"]=chosen
        supported+=1
        protected+=len(chosen)
        close+=sum(j>=250 for j in chosen)
        if supported%8==0:
            print(f"Re-scored {supported} target fit heads",flush=True)
    assert next(cases,None) is None
    guide["head_protection"]={"source":o.audit.name,"reference_reranker":"pinned MiniLM, singleton scores",
                              "target_fit_queries":supported,"known_exact_head_slots":protected,
                              "known_exact_head_slots_at_retrieval_rank_250_or_worse":close}
    o.out.write_text(json.dumps(guide,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(guide["head_protection"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
