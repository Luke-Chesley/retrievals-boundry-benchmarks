"""Replay a fitted candidate selector on a disjoint ESCI query slice without refitting."""
import argparse
import json
from pathlib import Path

import numpy as np

from esci_complementary_tails import orders
from esci_pairwise_tail_gate import candidates, report, verify_head, vocabulary
from run import raw_vectors, unit
from token_two_sided_eligibility import esci_inputs
from wands_transfer import normalized_query


def run(o):
    from tokenizers import Tokenizer
    if abs(o.offset-6750)<256:
        raise ValueError("The test slice would overlap the original 256-query window")
    fitted=json.loads(o.recipe.read_text())
    models=json.loads(Path("models.json").read_text())
    order={}
    reference=None
    old_queries={normalized_query(s) for s in esci_inputs(
        argparse.Namespace(cache=o.cache,model=fitted["primary"],threads=o.threads),models[fitted["primary"]])[0]}
    for m in (fitted["primary"],fitted["alternate"]):
        cfg=models[m]
        opts=argparse.Namespace(cache=o.cache,model=m,threads=o.threads,esci_offset=o.offset)
        q,products,d,truth,groups=esci_inputs(opts,cfg)
        indices=[i for i in groups["test"] if normalized_query(q[i]) not in old_queries]
        texts=[q[i] for i in indices]
        if reference is None:
            reference=(q,products,truth,indices)
        elif reference!=(q,products,truth,indices):
            raise ValueError("The two encoders must be evaluated on the same catalog and query slice")
        tk_dir=o.cache/"models"/(m+"-"+cfg["revision"][:8])
        tk=Tokenizer.from_file(str(tk_dir/"tokenizer.json"))
        tk.enable_truncation(max_length=128)
        tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
        raw=unit(raw_vectors(str(tk_dir/"model.onnx"),tk,cfg,texts,o.threads))
        order[m]=orders(raw@d.T,2000)
        print(f"{m}: froze {len(texts)} disjoint query rankings",flush=True)
    base,alt=(order[fitted[k]] for k in ("primary","alternate"))
    labels=[truth[i] for i in indices]
    title_tokens=[vocabulary(t) for t in products]
    weight=np.asarray(fitted["standardized_feature_weights"])
    center=np.asarray(fitted["scaler_mean"])
    scale=np.asarray(fitted["scaler_scale"])
    ranked=[]
    for i,query in enumerate(texts):
        proposals=candidates(base[i],alt[i],query,title_tokens)
        if proposals:
            js,xx=zip(*proposals)
            scores=((np.asarray(xx)-center)/scale)@weight
            ranked.append(sorted(zip(js,map(float,scores)),key=lambda a:(-a[1],a[0])))
        else:
            ranked.append([])
    states={}
    for penalty,settings in fitted["variants"].items():
        k,t=settings["max_swaps"],settings["minimum_margin"]
        states[penalty]={"max_swaps":k,"minimum_margin":t,"test":report(ranked,base,labels,range(len(texts)),t,k)}
    out={"recipe":o.recipe.name,"primary":fitted["primary"],"alternate":fitted["alternate"],
         "original_test_offset":6750,"new_test_offset":o.offset,"test_queries":len(texts),"catalog_titles":len(products),
         "scope":"Locked learned coefficients, feature scaling and validation thresholds. A disjoint official test slice and its separately sampled indexed catalog. No re-fit or re-selection. Exclude normalized queries that overlap the original benchmark.",
         "variants":states}
    if o.rerank:
        setting=states["0.0"]
        out["frozen_reranker"]=verify_head(o,ranked,base,texts,products,labels,range(len(texts)),
                                           setting["max_swaps"],setting["minimum_margin"])
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--offset",type=int,default=5500)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--rerank",action="store_true")
    p.add_argument("--rerank-singleton",action="store_true")
    p.add_argument("--cross-encoder",choices=("minilm","bge"),default="minilm")
    run(p.parse_args())
