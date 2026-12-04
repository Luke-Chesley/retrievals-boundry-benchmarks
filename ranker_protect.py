"""Protect established E5 head rankings while fitting boundary repairs.

Fits only existing final LayerNorm scale/bias. This experiment adds explicit
cosine-score gap preservation to the published boundary shortlist objective.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from benchmark import bootstrap, download
from weight_distill import lists
from weight_edit import DATA, forward_raw, l2, model_info
from weight_lab import METRICS, bundle, evaluate, record, top500, write_checkpoint

TEMP = .025
STRONG = .8
MIX = .55
REG = .2
ALPHAS = (0., .3, 1., 3., 10., 30., 100.)
SCALES = (.75, 1.5, 3.)


def gap_matrix(kind):
    """Rows encode known-order score gaps; no absolute score is anchored."""
    pairs = [(i, j) for i in range(10) for j in range(i+1, 10)]
    if kind == "head_guard":
        pairs.extend((i,j) for i in range(10) for j in (10, 14, 19))
    if kind not in ("head","head_guard"):
        raise ValueError(kind)
    m = np.zeros((len(pairs), 20), np.float32)
    ix = np.arange(len(pairs))
    i,j = np.array(pairs).T
    m[ix,i],m[ix,j] = 1,-1
    return m


def inv_project(q):
    denom = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    return q/denom, denom


def backproject(q, norm, diff):
    return (diff - q*(q*diff).sum(axis=1, keepdims=True))/norm


def teacher_data(bundles, g, b):
    sources = [lists(B, g, b, "boundary") for B in bundles.values()]
    sources = [s for s in sources if s]
    weights = np.concatenate([np.full(len(s),1/(len(s)*len(sources)),np.float32) for s in sources])
    h,d,y,mask = (np.stack(x) for x in zip(*(row for s in sources for row in s)))
    base = l2(h*g+b)
    logits = (d @ base[:,:,None])[:,:,0]/TEMP
    logits = np.where(mask,logits,-1e5)
    original=np.exp(logits-logsumexp(logits,axis=1)[:,None])
    return h,d,(1-MIX)*original+MIX*y,mask,weights


def prepare_views(B,g,b):
    raw=B["norm"]*g+b
    scores=l2(raw)@B["doc"].T
    order=np.argsort(-scores,axis=1,kind="stable")[:,:2000]
    y=np.take_along_axis(B["labels"],order,axis=1)
    baseline=evaluate(raw,B,np.arange(len(raw)))
    strong=baseline[:,2]>=STRONG
    miss=np.any(y[:,500:]>0,axis=1)
    B.update(raw=raw, order=order, baseline=baseline, strong=strong, miss=miss)


def anchor_data(bundles,g,b):
    inputs=[]
    for B in bundles.values():
        ix=B["fit"][B["strong"][B["fit"]]]
        if len(ix):
            inputs.append((B["norm"][ix],B["doc"][B["order"][ix,:20]]))
    h=np.concatenate([x[0] for x in inputs])
    d=np.concatenate([x[1] for x in inputs])
    a_weight=np.concatenate([np.full(len(x[0]),1/(len(inputs)*len(x[0])),np.float32) for x in inputs])
    s0=(d@l2(h*g+b)[:,:,None])[:,:,0]
    return h,d,s0,a_weight


def anchor_value(qa,da,s0,wa,incidence):
    """Returns loss and analytic gradient wrt normalized query vectors."""
    residual=(((da@qa[:,:,None])[:,:,0]-s0)/TEMP)@incidence.T
    w=wa/len(incidence)
    gv=((residual@incidence)[:,None,:]@da)[:,0,:]*w[:,None]/TEMP
    return .5*float(w@(residual*residual).sum(axis=1)),gv


def fit_one(teacher,anchors,g,b,alpha,incidence):
    h,d,y,mask,w=teacher
    ha,da,s0,wa=anchors
    q0=h*g+b
    a0=ha*g+b
    dim=len(g)

    def objective(v):
        dg,db=v.astype(np.float32).reshape(2,dim)
        q,qn=inv_project(q0+h*dg+db)
        logits=(d@q[:,:,None])[:,:,0]/TEMP
        logits=np.where(mask,logits,-1e5)
        z=logsumexp(logits,axis=1)
        err=np.exp(logits-z[:,None])-y
        dq=((err[:,None,:]@d)[:,0,:])*w[:,None]/TEMP
        grad=backproject(q,qn,dq)
        value=float(w@(z-(y*logits).sum(axis=1)))+.5*REG*(v@v)
        gg=(grad*h).sum(0)
        gb=grad.sum(0)
        if alpha:
            qa,na=inv_project(a0+ha*dg+db)
            av,dqa=anchor_value(qa,da,s0,wa,incidence)
            ga=backproject(qa,na,dqa)
            value+=alpha*av
            gg+=alpha*(ga*ha).sum(0)
            gb+=alpha*ga.sum(0)
        return value,np.r_[gg,gb].astype(np.float64)+REG*v

    sol=minimize(objective,np.zeros(2*dim),method="L-BFGS-B",jac=True,
                 options={"maxiter":55,"gtol":1e-6})
    if not np.isfinite(sol.x).all():
        raise ArithmeticError(sol.message)
    return sol.x.astype(np.float32).reshape(2,dim), {"iterations":int(sol.nit),
        "optimizer_success":bool(sol.success),"status":str(sol.message)}


def diagnostics(raw,B,ix):
    """Actual per-query head drift & membership, against frozen rankings."""
    d=B["doc"][B["order"][ix,:20]]
    old=(d@l2(B["raw"][ix])[:,:,None])[:,:,0]
    new=(d@l2(raw)[:,:,None])[:,:,0]
    drift=((new-old)@gap_matrix("head").T)
    gap_rms=np.sqrt((drift**2).mean(axis=1))
    new_top=top500(l2(raw)@B["doc"].T)[:,:10]
    retention=(B["order"][ix,:10,None]==new_top[:,None,:]).any(2).mean(1)
    return gap_rms,retention


def cohorts(B,ix):
    strong,miss=B["strong"][ix],B["miss"][ix]
    return dict(all=np.ones(len(ix),bool),strong=strong,boundary_miss=miss,
                weak_boundary=miss&~strong,strong_boundary=strong&miss)


def avg(values):
    return np.mean(values,axis=0)


def choose(names, validation):
    """Fixed guardrail and objective; jointly tune anchor and edit amplitude."""
    eligible=[k for k in names if validation[k]["strong"]["first_ndcg_delta"]>=-.001
              and validation[k]["all"]["downstream_delta"]>=-.001]
    if not eligible:
        return "frozen"
    return max(eligible,key=lambda n: (validation[n]["boundary_miss"]["set_gain_delta"],
        -validation[n]["strong"]["mean_gap_rms"]))


def ci_mean(values,seed=1234):
    lo,hi=bootstrap(values,seed)
    return {"mean":float(values.mean()),"ci":[float(lo),float(hi)]}


def run(cache,threads):
    model="e5"
    cfg=json.loads(Path("models.json").read_text())
    c=cfg[model]
    folder=cache/"models"/(model+"-"+c["revision"][:8])
    path,tok=folder/"model.onnx",folder/"tokenizer.json"
    remote=f"https://huggingface.co/{c['id']}/resolve/{c['revision']}/"
    download(remote+c["onnx"],path)
    download(remote+"tokenizer.json",tok)
    _,_,(g,b)=model_info(path)
    comps={}
    for name in DATA:
        B=bundle(cache,model,cfg,name,threads)
        # Verify the row order is keyed by pinned model and exact query contents.
        digest=hashlib.sha256(json.dumps([c,B["texts"]]).encode()).hexdigest()[:20]
        raw_file=cache/f"protect-raw-{name}-{digest}.npy"
        if not raw_file.exists():
            np.save(raw_file,forward_raw(path,tok,c,B["texts"],threads),allow_pickle=False)
        raw=np.load(raw_file,allow_pickle=False)
        B["norm"]=(raw-b)/g
        prepare_views(B,g,b)
        np.testing.assert_allclose(B["raw"],raw,atol=1e-6,rtol=1e-6)
        comps[name]=B
    teacher,anchors=teacher_data(comps,g,b),anchor_data(comps,g,b)
    opts={"frozen":np.zeros((2,len(g)),np.float32)}
    prev=json.loads(Path("results/weight_lab/distill/e5.json").read_text())
    for out_name,key in [("prior_distill",prev["winners"]["set"]),("prior_bias","prior")]:
        edit=prev["results"][key]["edit"]
        opts[out_name]=np.stack([np.asarray(edit.get(k,np.zeros_like(g)),np.float32) for k in ("g","b")])
    optim={}
    fit_inputs=[("unprotected",0.,"head")]+[(f"{k}_a{a:g}",a,k)
         for k in ("head","head_guard") for a in ALPHAS[1:]]
    for label,alpha,kind in fit_inputs:
        deltas,optim[label]=fit_one(teacher,anchors,g,b,alpha,gap_matrix(kind))
        for scale in SCALES:
            opts[f"{label}_s{scale:g}"]=deltas*scale
    print("fit complete; evaluating validation grid",flush=True)
    valid={}
    for key,(dg,db) in opts.items():
        row={}
        for B in comps.values():
            ix=B["val"]
            raw=B["norm"][ix]*(g+dg)+(b+db)
            delta=evaluate(raw,B,ix)-B["baseline"][ix]
            gap,retain=diagnostics(raw,B,ix)
            for cohort,mask in cohorts(B,ix).items():
                if mask.any():
                    row.setdefault(cohort,[]).append([*avg(delta[mask]),float(gap[mask].mean()),float(retain[mask].mean())])
        valid[key]={name:dict(zip(("set_gain_delta","recall_delta","first_ndcg_delta","downstream_delta",
                     "mean_gap_rms","top10_survival"),map(float,avg(y)))) for name,y in row.items()}
    protected=choose(["frozen"]+[k for k in opts if k.startswith("head")],valid)
    unprotected=choose(["frozen"]+[k for k in opts if k.startswith("unprotected")],valid)
    print("frozen validation selections:",protected,unprotected,flush=True)
    paired_scale="unprotected_s"+(protected.rsplit("_s",1)[-1] if protected!="frozen" else "1.5")
    finalists=list(dict.fromkeys([protected,unprotected,paired_scale,"frozen","prior_bias","prior_distill"]))
    test_cache={}
    for key in finalists:
        dg,db=opts[key]
        target=path if key=="frozen" else cache/f"protect-e5-{key}.onnx"
        changed={} if key=="frozen" else write_checkpoint(path,target,{"g":dg,"b":db},np.array([],int))
        per={}
        for n,B in comps.items():
            ix=B["test"]
            actual=forward_raw(target,tok,c,[B["texts"][i] for i in ix],threads)
            estimate=B["norm"][ix]*(g+dg)+(b+db)
            np.testing.assert_allclose(actual,estimate,atol=3e-5,rtol=3e-5)
            metrics=evaluate(actual,B,ix)
            np.testing.assert_allclose(metrics.mean(0),evaluate(estimate,B,ix).mean(0),atol=.0005,rtol=0)
            per[n]=dict(metrics=metrics,diag=diagnostics(actual,B,ix),error=float(np.max(abs(actual-estimate))))
        test_cache[key]=(changed,per)
    out={}
    for key,(changed,per) in test_cache.items():
        a={"edit":{"g":opts[key][0].tolist(),"b":opts[key][1].tolist()},"changed":changed,"test":{}}
        for n,B in comps.items():
            ix=B["test"]
            masks=cohorts(B,ix)
            base=test_cache["frozen"][1][n]["metrics"]
            previous=test_cache["prior_distill"][1][n]["metrics"]
            matched=test_cache[paired_scale][1][n]["metrics"]
            gap,retain=per[n]["diag"]
            m=per[n]["metrics"]
            a["test"][n]={"max_affine_replay_error":per[n]["error"],"cohorts":{
                k:{"n":int(mask.sum()),"against_frozen":record(m[mask],base[mask]),
                   "against_prior_distill":record(m[mask],previous[mask]),
                   "against_unprotected_same_scale":record(m[mask],matched[mask]),
                   "original_top10_gap_rms":ci_mean(gap[mask]),
                   "original_top10_survival":ci_mean(retain[mask])}
                for k,mask in masks.items() if mask.any()}}
        out[key]=a
    return dict(method={"model":model,"strong_definition":"frozen first-stage nDCG@10 >= 0.80",
                       "boundary_miss_definition":"at least one judged relevant frozen rank 501-2000",
                       "temperature":TEMP,"mix":MIX,"ridge":REG,
                       "alphas":ALPHAS,"scales":SCALES,
                       "fit_shortlists":len(teacher[0]),"fit_strong_anchors":len(anchors[0]),
                       "selection":"maximize mean boundary-miss SetGain@500; protect strong nDCG@10 and overall MiniLM nDCG@10 to within 0.10 pp; break ties by strong gap distortion; equal dataset weight"},
                cohorts={n:{p:{k:int(m.sum()) for k,m in cohorts(B,B[p]).items()} for p in ["fit","val","test"]}
                         for n,B in comps.items()}, winners={"protected":protected,"unprotected":unprotected,
                       "unprotected_same_scale":paired_scale},validation=valid,optimizer=optim,test=out)


def norm_control(cache,threads,previous):
    """Post-hoc amplitude control; no winner is changed or newly selected."""
    model="e5"
    cfg=json.loads(Path("models.json").read_text())
    c=cfg[model]
    folder=cache/"models"/(model+"-"+c["revision"][:8])
    path,tok=folder/"model.onnx",folder/"tokenizer.json"
    _,_,(g,b)=model_info(path)
    winner=previous["winners"]["protected"]
    if winner=="frozen":
        return {"result":"Frozen selected; no nonzero edit to norm-match."}
    edits=previous["test"]
    protected=np.array([edits[winner]["edit"][k] for k in ("g","b")],np.float32)
    unprotected=np.array([edits[previous["winners"]["unprotected_same_scale"]]["edit"][k]
                          for k in ("g","b")],np.float32)
    factor=float(np.linalg.norm(protected)/max(np.linalg.norm(unprotected),1e-12))
    matched=unprotected*factor
    checkpoint=cache/"protect-e5-unprotected-norm-match.onnx"
    other=cache/f"protect-e5-{winner}.onnx"
    # Can run from the published JSON independently of the initial cache.
    write_checkpoint(path,other,dict(zip(("g","b"),protected)),np.array([],int))
    changed=write_checkpoint(path,checkpoint,dict(zip(("g","b"),matched)),np.array([],int))
    out={}
    for ds in DATA:
        B=bundle(cache,model,cfg,ds,threads,fit_test=False)
        ix=B["test"]
        raw=forward_raw(path,tok,c,B["texts"],threads)
        B["norm"]=(raw-b)/g
        prepare_views(B,g,b)
        up=forward_raw(checkpoint,tok,c,B["texts"],threads)
        pr=forward_raw(other,tok,c,B["texts"],threads)
        np.testing.assert_allclose(up,B["norm"]*(g+matched[0])+(b+matched[1]),rtol=3e-5,atol=3e-5)
        mu=evaluate(up,B,ix)
        mp=evaluate(pr,B,ix)
        gu,ru=diagnostics(up,B,ix)
        gp,rp=diagnostics(pr,B,ix)
        out[ds]={k:{"n":int(mask.sum()),"protected_minus_norm_matched":record(mp[mask],mu[mask]),
            "gap_drift_protected_minus_norm_matched":ci_mean((gp-gu)[mask]),
            "top10_survival_protected_minus_norm_matched":ci_mean((rp-ru)[mask])}
                 for k,mask in cohorts(B,ix).items() if mask.any()}
    return dict(protected=winner,norm_match_factor=factor,changed=changed,
                edit=dict(zip(("g","b"),matched.tolist())),test=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/ranker_followup/protect.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--norm-check",type=Path,help="Run the post-hoc norm control from a saved protect.json")
    a=p.parse_args()
    res=norm_control(a.cache,a.threads,json.loads(a.norm_check.read_text())) if a.norm_check else run(a.cache,a.threads)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(res,separators=(",",":"))+"\n")
    print(res.get("winners",res.get("norm_match_factor")),flush=True)
