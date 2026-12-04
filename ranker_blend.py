"""Interpolate direct query-edit checkpoints and select on validation only."""
import argparse
import json
from pathlib import Path

import numpy as np

from weight_edit import DATA, forward_raw, model_info
from weight_lab import METRICS, bundle, evaluate, record, write_checkpoint


def select(val):
    """Prefer higher MiniLM nDCG under first-stage and set-quality guardrails."""
    acceptable = [k for k, x in val.items() if x[0] >= -.0025 and x[2] >= -.0025]
    return max(acceptable, key=lambda k: (val[k][3], val[k][0], val[k][2], k == "frozen"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--signal",type=Path,help="Optional direct-edit ONNX query checkpoint")
    p.add_argument("--protect",type=Path,help="Optional direct-edit ONNX query checkpoint")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,default=Path("results/ranker_followup/blend.json"))
    opt=p.parse_args()
    cfg=json.loads(Path("models.json").read_text())
    key="e5"
    folder=opt.cache/"models"/(key+"-"+cfg[key]["revision"][:8])
    origin=folder/"model.onnx"
    tok=folder/"tokenizer.json"
    _,_,(g0,b0)=model_info(origin)
    def rebuild(kind, explicit):
        if explicit is not None:
            return explicit
        report=json.loads(opt.out.with_name(kind+".json").read_text())
        if kind=="signal":
            key=report["selection"]["signal_or_frozen"]
            edit=report["test"][key].get("recipe",{})
            if not edit and key!="frozen":
                raise ValueError(f"Missing signal recipe: {key}")
        else:
            key=report["winners"]["protected"]
            edit=report["test"][key]["edit"]
        checkpoint=opt.cache/f"ranker-followup-{kind}-endpoint.onnx"
        write_checkpoint(origin,checkpoint,{k:np.asarray(v,np.float32) for k,v in edit.items()},
                         np.empty(0,dtype=int))
        return checkpoint
    paths=(rebuild("signal",opt.signal),rebuild("protect",opt.protect))
    s,p=(model_info(path)[2] for path in paths)
    # Validate that endpoints change only these two parameters, or the blend
    # would not actually represent the provided deployments.
    import hashlib
    def fixed_graph(path):
        from weight_edit import BIAS, WEIGHT
        m,_,_=model_info(path)
        hash_=hashlib.sha256()
        for n in m.graph.node:
            hash_.update(n.SerializeToString())
        for t in m.graph.initializer:
            if t.name not in (WEIGHT,BIAS):
                hash_.update(t.SerializeToString())
        return hash_.hexdigest()
    assert fixed_graph(origin)==fixed_graph(paths[0])==fixed_graph(paths[1])
    menu={"frozen":(g0,b0),"signal":s,"protect":p}
    dist=json.loads(Path("results/weight_lab/distill/e5.json").read_text())
    recipe=dist["results"][dist["winners"]["set"]]["edit"]
    menu["prior_distill"]=(g0+np.asarray(recipe.get("g",0),np.float32),
                           b0+np.asarray(recipe.get("b",0),np.float32))
    for a in (.25,.5,.75):
        menu[f"signal_share_{a:g}"]=tuple(a*left+(1-a)*right for left,right in zip(s,p))
    data={}
    for name in DATA:
        B=bundle(opt.cache,key,cfg,name,opt.threads)
        raw_cache=opt.cache/f"weight-edit-raw-{name}-{key}.npy"
        raw=(np.load(raw_cache,allow_pickle=False) if raw_cache.exists()
             else forward_raw(origin,tok,cfg[key],B["texts"],opt.threads))
        assert len(raw)==len(B["texts"])
        data[name]=B,(raw-b0)/g0
    def scores(recipe,which):
        g,b=recipe
        return {name:evaluate(H[B[which]]*g+b,B,B[which]) for name,(B,H) in data.items()}
    control=scores(menu["frozen"],"val")
    val={k:np.mean([(x-control[n]).mean(0) for n,x in scores(recipe,"val").items()],0)
         for k,recipe in menu.items()}
    picked=select(val)
    baseline=scores(menu["frozen"],"test")
    prior=scores(menu["prior_distill"],"test")
    ckpt=opt.cache/"ranker-followup-blend-selected-e5.onnx"
    g,b=menu[picked]
    changes=write_checkpoint(origin,ckpt,{"g":g-g0,"b":b-b0}, np.empty(0,dtype=int))
    results={}
    for k in dict.fromkeys((picked,"signal","protect","prior_distill")):
        out=scores(menu[k],"test")
        if k==picked:
            for name,(B,H) in data.items():
                ix=B["test"]
                actual=forward_raw(ckpt,tok,cfg[key],[B["texts"][i] for i in ix],opt.threads)
                np.testing.assert_allclose(actual,H[ix]*g+b,atol=3e-5,rtol=3e-5)
                out[name]=evaluate(actual,B,ix)
        results[k]={n:{"vs_frozen":record(x,baseline[n]),"vs_prior_distill":record(x,prior[n])}
                    for n,x in out.items()}
    opt.out.parent.mkdir(exist_ok=True,parents=True)
    opt.out.write_text(json.dumps({"picked":picked,"metric_order":METRICS,
                                   "validation":{k:v.tolist() for k,v in val.items()},
                                   "test":results,"checkpoint_values_changed":changes,
                                   "gamma":g.tolist(),"beta":b.tolist()},indent=2)+"\n")
    print(picked,changes)


if __name__=="__main__":
    main()
