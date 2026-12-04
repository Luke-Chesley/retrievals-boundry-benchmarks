"""Paired comparison against the prior bias edit, not just the frozen model."""
import argparse
import json
from pathlib import Path

import numpy as np

from weight_edit import DATA, MODELS, forward_raw
from weight_lab import bundle, evaluate, materialize_recipe, record


def compare(cache, root, base, cfg, threads, datasets):
    paths=[root,root/"projection",root/"distill"]
    docs={f.name:json.loads((f/f"{base}.json").read_text()) for f in paths if (f/f"{base}.json").exists()}
    cases={}
    for phase,d in docs.items():
        for goal,key in d["winners"].items():
            name=d["results"][key]["checkpoint_file"]
            cases.setdefault(name,[]).append(f"{phase}:{goal}")
        prefix={"projection":"projection_","distill":"distill_"}.get(phase)
        if prefix:
            key=next(k for k in d["results"] if k.startswith(prefix))
            recipe=d["results"][key]
            name=recipe.get("checkpoint_file",f"lab-{base}-{phase}-family.onnx")
            if not (cache/name).exists():
                materialize_recipe(cache,cfg,base,d,key,cache/name)
            cases.setdefault(name,[]).append(f"{phase}:family-champion")
    shared=docs["weight_lab"]
    incumbent=cache/shared["results"]["prior"]["checkpoint_file"]
    model=cfg[base]
    folder=cache/"models"/(base+"-"+model["revision"][:8])
    tok=folder/"tokenizer.json"
    result={}
    for ds in datasets:
        B=bundle(cache,base,cfg,ds,threads,fit_test=False)
        te=B["test"]
        def get(p):
            return evaluate(forward_raw(p,tok,model,B["texts"],threads),B,te)
        old=get(incumbent)
        result[ds]={}
        for key,roles in cases.items():
            delta=record(get(cache/key),old)
            result[ds].update({role:delta for role in roles})
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--root",type=Path,default=Path("results/weight_lab"))
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--transfer",action="store_true")
    o=p.parse_args()
    cfg=json.loads(Path("models.json").read_text())
    models=(o.model,) if o.model else MODELS
    results={m:compare(o.cache,o.root,m,cfg,o.threads,("fiqa",) if o.transfer else DATA) for m in models}
    name="against-prior"+("-fiqa" if o.transfer else "")+("-"+o.model if o.model else "")
    (o.root/(name+".json")).write_text(json.dumps(results,indent=2)+"\n")
