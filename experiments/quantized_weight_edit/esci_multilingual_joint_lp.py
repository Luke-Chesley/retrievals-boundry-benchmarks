"""Fit physical patches jointly to two development locales under matched safeguards."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from esci_multilingual_cutoff_lp import (
    CFG,MODEL,ENCODER_SHA,check_asset,catalogue,qat,
    forward_raw,layer_norm_parameters,materialize,model_info,
)
from fit_boundary_margin_lp import candidate_report,fit_step
from fit_expanded_cutoff_lp import all_targets
from fit_refreshed_margin_lp import cutoff_negatives,linearize,pack


def fit_inputs(item,ckpt,tok,threads,protect_outside):
    texts,docs,truth,_,_=item
    raw,hidden=forward_raw(ckpt,tok,CFG,texts["fit"],threads,return_normalized=True)
    vs,vs_hidden=forward_raw(ckpt,tok,CFG,texts["val"],threads,return_normalized=True)
    plain=forward_raw(ckpt,tok,CFG,texts["val"],threads)
    ranks=qat.score_ranks(raw,docs,127,1000)
    targets=all_targets(ranks,truth["fit"])
    rm,rj=linearize(qat,raw,hidden,docs,127,pack(targets,cutoff_negatives(ranks,targets)))
    guards=[]
    for i,r in enumerate(ranks):
        protected=[int(j) for j in r[449:500] if truth["fit"][i].get(j) in (2,3)]
        if protected:
            guards.append((i,protected,int(r[500])))
    gm,gj=linearize(qat,raw,hidden,docs,127,guards)
    gm,gj=gm[gm>0],gj[gm>0]
    outside=[]
    if protect_outside:
        for i,r in enumerate(ranks):
            bad=[int(j) for j in r[500:625] if truth["fit"][i].get(j)==0][:3]
            if bad:
                # Protect the positive margin between the reference cutoff product
                # and the judged Irrelevant immediately outside it.
                outside.append((i,[int(r[499])]*len(bad),bad))
    nm,ng=linearize(qat,raw,hidden,docs,127,outside) if outside else (np.empty(0),np.empty((0,rj.shape[1])))
    positive=nm>0
    ncount=int(np.count_nonzero(positive))
    gm=np.r_[gm,nm[positive]]
    gj=np.vstack([gj,ng[positive]])
    base=qat.score_ranks(plain,docs,127,500)
    return {"rm":rm,"rj":rj,"gm":gm,"gj":gj,"docs":docs,"labels":truth["val"],"queries":texts["val"],
            "val_raw":vs,"val_hidden":vs_hidden,"base":base,
            "measure":qat.measure(base,truth["val"],range(len(base))),
            "outside_guards":ncount,"fit_queries_with_outside_guards":len(outside)}


def orders(gradients):
    """Shared strength and sign agreement are fit statistics, not test-derived masks."""
    means=np.vstack([x.mean(0) for x in gradients])
    means=means/np.maximum(np.linalg.norm(means,axis=1,keepdims=True),1e-12)
    agreement=means[0]*means[1]>0
    conservative=np.argsort(-np.min(np.abs(means),axis=0),kind="stable")
    return {"mean":np.argsort(-np.abs(means.mean(0)),kind="stable"),
            "agree":conservative[agreement[conservative]]}, means


def decide(values):
    """At least one locale must improve Exact without losses to the other."""
    deltas=np.vstack([v["delta"] for v in values.values()])
    return (np.all(deltas[:,0]>=-1e-12) and np.any(deltas[:,0]>1e-12) and
            np.all(deltas[:,1]>=-.0025) and np.all(deltas[:,2]>=-.0025) and np.all(deltas[:,3]<=1e-12))


def measure(inputs, predicted):
    b=inputs["base"]
    r=qat.score_ranks(predicted,inputs["docs"],127,500)
    d=(qat.measure(r,inputs["labels"],range(len(b)))-inputs["measure"]).mean(0)
    return {"delta":d.tolist(),"replaced":sum(500-len(set(a)&set(x)) for a,x in zip(b,r))}


def score(values):
    return (-min(v["delta"][0] for v in values.values()),
            -sum(v["delta"][0] for v in values.values()),
            sum(v["replaced"] for v in values.values()))


def run(o):
    source=json.loads(o.previous.read_text())
    if source["model"]!=CFG["id"] or source["revision"]!=CFG["revision"]:
        raise ValueError("Benchmark has a different locked encoder")
    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=root/"model.onnx",root/"tokenizer.json"
    for f,sha in zip((ckpt,tok),ENCODER_SHA):
        check_asset(f,sha)
    m,p,(gamma,beta)=model_info(ckpt,allow_zero=True)
    tensor,_=layer_norm_parameters(m)
    del m,p
    items={locale:catalogue(o,locale) for locale in ("es","jp")}
    fit={locale:fit_inputs(item,ckpt,tok,o.threads,o.protect_outside) for locale,item in items.items()}
    if any(len(fit[k]["rm"])!=source["fit"][k]["fit_pairs"] or
           len(fit[k]["docs"])!=source["fit"][k]["local_catalog_size"] for k in items):
        raise ValueError("Not the same fixed local fit pools")
    support,means=orders([x["rj"] for x in fit.values()])
    rm,rj,gm,gj=(np.concatenate([x[axis] for x in fit.values()]) for axis in ("rm","rj","gm","gj"))
    equal=np.concatenate([np.full(len(x["rm"]),.5/len(x["rm"])) for x in fit.values()])
    out={"scope":"Joint Spanish and Japanese fit: each locale supplies half of the repair hinge weight and contributes all positive protected incumbent constraints. Compare mean signed derivative support against agreeing-sign coordinates ranked by the weaker locale. Guard both validation locales and evaluate the physically stored edits on both official test pools. The established multilingual candidate cohorts are reused, not independent confirmation.",
         "model":CFG["id"],"revision":CFG["revision"],"individual_candidate_report":o.previous.name,
         "fit_gradient_cosine":float(means[0]@means[1]),
         "fit_gradients_same_nonzero_sign":int(np.count_nonzero(means[0]*means[1]>0)),
         "methods":{},"test":{}}
    if o.protect_outside:
        out["scope"]+=(" This variant adds up to three positive fit guard margins per query against "
                       "judged Irrelevant items at baseline ranks 501–625, preserving at least 75% "
                       "of each original cutoff-to-item score gap in the linearized fit.")
        out["outside_guards"]={k:{"positive_fit_guards":v["outside_guards"],
                                  "fit_queries_with_outside_guards":v["fit_queries_with_outside_guards"]}
                              for k,v in fit.items()}
    picked={}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        path=Path(td)/"candidate.onnx"
        for name,order in support.items():
            candidates=[]
            for size in (12,24,48):
                for budget in (.08,.24,.48):
                    k=order[:size]
                    d=fit_step(rm,rj,gm,gj,k,budget,.75,goal=1e-6,repair_weights=equal)
                    val={locale:measure(x,x["val_raw"]+x["val_hidden"]*d) for locale,x in fit.items()}
                    candidates.append(({"width":len(k),"budget":budget,"validation":val},d))
            best,vec={"width":0,"budget":0,"validation":{
                        k:{"delta":[0.,0.,0.,0.],"replaced":0} for k in fit}},gamma
            checked=[]
            for prop,d in sorted((a for a in candidates if decide(a[0]["validation"])),
                                 key=lambda a:score(a[0]["validation"]))[:3]:
                v=(gamma+d).astype(gamma.dtype)
                if not np.any(v!=gamma):
                    continue
                assert materialize(ckpt,path,v,beta)==np.count_nonzero(v!=gamma)
                actual={locale:measure(x,forward_raw(path,tok,CFG,x["queries"],o.threads)) for locale,x in fit.items()}
                checked.append({"width":prop["width"],"budget":prop["budget"],"validation":actual})
                if decide(actual) and score(actual)<score(best["validation"]):
                    best,vec=checked[-1],v
            picked[name]=vec
            out["methods"][name]={"trial_results":[p for p,_ in candidates],
                                  "physical_validation":checked,"chosen":best,
                                  "stored_edits":[{"tensor":tensor,"coordinate":int(j),
                                                   "stored_delta":float(vec[j]-gamma[j])}
                                                  for j in np.flatnonzero(vec!=gamma)]}
            print(name,best,flush=True)
        for locale,(texts,docs,truth,_,_) in items.items():
            base=qat.score_ranks(forward_raw(ckpt,tok,CFG,texts["test"],o.threads),docs,127,500)
            result={"identity":base}
            for name,vec in picked.items():
                if np.array_equal(vec,gamma):
                    result[name]=base
                else:
                    materialize(ckpt,path,vec,beta)
                    result[name]=qat.score_ranks(forward_raw(path,tok,CFG,texts["test"],o.threads),docs,127,500)
            out["test"][locale]=candidate_report(qat,result,truth["test"],range(len(base)))
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--protect-outside",action="store_true",help="Protect fit margins against known Irrelevant outsiders")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
