"""Shuffle fitted parameter locations as a same-count, same-dose physical control."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from esci_layernorm_head_replay import run as replay
from weight_edit import layer_norm_parameters, model_info


def run(o):
    data=json.loads(o.recipe.read_text())
    m=data["model"]
    cfg=json.loads(Path("models.json").read_text())[m]
    ckpt=o.cache/"models"/(m+"-"+cfg["revision"][:8])/"model.onnx"
    graph,_,orig=model_info(ckpt,allow_zero=True)
    sizes=dict(zip(layer_norm_parameters(graph),map(len,orig)))
    del graph
    edits=data["float_and_quant_fit"][o.mode]["stored_edits"]
    groups=defaultdict(list)
    for e in edits:
        groups[e["tensor"]].append(e)
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in o.seeds:
            rng=np.random.default_rng(seed)
            shuffled=[]
            for tensor,values in sorted(groups.items()):
                original={e["coordinate"] for e in values}
                available=[i for i in range(sizes[tensor]) if i not in original]
                for edit,j in zip(values,rng.choice(available,len(values),replace=False)):
                    shuffled.append({**edit,"coordinate":int(j)})
            record={"model":data["model"],"bits":data["bits"],"requested_esci_split":data["requested_esci_split"],
                    "metrics":data["metrics"],"float_and_quant_fit":{o.mode:{"stored_edits":shuffled}}}
            path=Path(tmp)/f"shuffle-{seed}.json"
            target=Path(tmp)/f"replay-{seed}.json"
            path.write_text(json.dumps(record))
            replay(SimpleNamespace(recipe=path,mode=o.mode,cache=o.cache,threads=o.threads,
                    test_offset=o.offset,queries=256,tail_slots=None,index_bits=None,include_graded500=True,
                    skip_rerank=True,rerank_judged_exact_only=False,out=target))
            results[str(seed)]={"shuffled_weights":shuffled,"replay":json.loads(target.read_text())}
    result={"scope":"Permute learned signed deltas to different distinct coordinate positions in the same LayerNorm tensor. No optimization and no refitting. The model, index precision, candidate budget and queries match the learned-control comparison.",
            "recipe":o.recipe.name,"mode":o.mode,"offset":o.offset,"replays":results}
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps({seed:v["replay"]["candidate_metrics"]["test_deltas"] for seed,v in results.items()}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--offset",type=int,default=6750)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seeds",type=int,nargs="+",default=[101,107,109])
    run(p.parse_args())
