"""Check whether a local MiniLM score repair survives different inference batches."""
import argparse
import json
from pathlib import Path
import numpy as np

from cross_encoder_weight import graph_run, pair_list, variants
from semantic_relevance import sample
from verifier_cache import assets, BATCH, run as cached_run


def main(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    path,tk=assets(o.cache)
    P,D,_=sample(o.cache,320,150,400,test_offset=650)
    fit,idx=pair_list(P["fit"],D)
    z,h=cached_run(fit,path,tk,o.threads,o.cache)
    L=P["fit"]["labels"];y=L[L>=0]
    src=onnx.load(str(path))
    scale=next(float(to_array(w).item()) for w in src.graph.initializer if w.name=="classifier.weight_scale")
    (_,p,n,gap),_=variants(z,h,scale,y,idx,255)
    cooked=onnx.load(str(path))
    recipe=json.loads(Path("experiments/single_result_edit/cross-sparse-expanded.json").read_text())["tests"]["64"]
    W=next(a for a in cooked.graph.initializer if a.name=="classifier.weight_quantized")
    original=to_array(W).copy()
    v=original.reshape(-1)
    for j,c in recipe["channels_and_integer_steps"]:
        v[j]=int(v[j])+c
    W.CopyFrom(from_array(original,W.name))
    pool,_=pair_list(P["test"],D)
    rng=np.random.default_rng(1)
    base=[fit[p],fit[n]]
    record={"alone":base}
    for i in range(10):
        record[f"mixed_batch_{i:02d}"]=base+[pool[j] for j in rng.choice(len(pool),BATCH-2,replace=False)]
    result={"selected_inversion":gap,"parameter_changes":recipe["parameters_changed"],
            "fitting_context_repaired_margin":recipe["correct_minus_wrong"],"batches":{}}
    for k,x in record.items():
        a=graph_run(src,tk,x,o.threads)[0]
        b=graph_run(cooked,tk,x,o.threads)[0]
        result["batches"][k]={"intact_correct_minus_complement":float(a[0]-a[1]),
             "edited_correct_minus_complement":float(b[0]-b[1]),
             "fixed_in_this_batch":bool(b[0]>b[1])}
        print(k,flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/batch-stability.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
