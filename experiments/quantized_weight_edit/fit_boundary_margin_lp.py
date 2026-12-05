"""Fit a sparse physical scale update with protected local boundary margins."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/"activation_ablation"))
sys.path.insert(0,str(LAB/"single_result_edit"))
from benchmark import encode
from esci_layernorm_select_served import candidate_report, project_judgments
from esci_matched_catalog import join_index
from semantic_relevance import sample
from token_two_sided_eligibility import esci_inputs
from wands_transfer import normalized_query
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def margin_gradient(rounded, direction, normalized_hidden, positive_minus_negative):
    """Differentiate cosine margin, treating row rounding as straight-through."""
    z=positive_minus_negative
    margin=z@direction
    jac=(z-margin[:,None]*direction)*normalized_hidden/max(1e-12,np.linalg.norm(rounded))
    return margin,jac


def fit_step(repair_margin,repair_jac,protect_margin,protect_jac,indices,budget,preserve,goal=.001,repair_weights=None):
    """Minimize mean positive hinge slack under an L1 budget and guard floors."""
    a=np.asarray(repair_jac)[:,indices]
    g=np.asarray(protect_jac)[:,indices]
    n=len(a); k=len(indices)
    left=sparse.csr_matrix(np.c_[-a,a])
    repair=sparse.hstack((left,-sparse.eye(n)),format="csr")
    guard=sparse.hstack((sparse.csr_matrix(np.c_[-g,g]),sparse.csr_matrix((len(g),n))),format="csr")
    cap=sparse.csr_matrix(np.r_[np.ones(2*k),np.zeros(n)][None,:])
    # Each known incumbent must retain a fraction of its original positive margin.
    weight=np.full(n,1/n) if repair_weights is None else np.asarray(repair_weights,dtype=float)
    if weight.shape!=(n,) or not np.all(np.isfinite(weight)) or np.any(weight<=0):
        raise ValueError("Fit pair weights must be finite, positive and match repair rows")
    weight=weight if repair_weights is None else weight/weight.sum()
    weights=np.r_[np.full(2*k,1e-5),weight]
    b=np.r_[repair_margin-goal,(1-preserve)*np.maximum(protect_margin,0.),budget]
    result=linprog(weights,A_ub=sparse.vstack((repair,guard,cap),format="csr"),b_ub=b,
                   bounds=[(0.,.08)]*(2*k)+[(0.,None)]*n,method="highs")
    if not result.success:
        raise ValueError(result.message)
    delta=np.zeros(repair_jac.shape[1],dtype=np.float32)
    delta[indices]=result.x[:k]-result.x[k:2*k]
    return delta


def collect(ranks,truth,docs,rounded,q,hidden):
    rm,rj,gm,gj=[],[],[],[]
    for i,row in enumerate(ranks):
        labels=truth[i]
        pairs=[]
        # At most two new Exact products; compare against a labeled weaker incumbent.
        weaker=[j for j in row[449:500] if labels.get(j) in (0,1)]
        missed=[j for j in row[500:650] if labels.get(j)==3][:2]
        pairs=[(hit,weaker[0]) for hit in missed] if weaker else []
        if pairs:
            pos,neg=np.asarray(pairs).T
            m,j=margin_gradient(rounded[i],q[i],hidden[i],docs[pos]-docs[neg])
            rm.extend(m); rj.extend(j)
        protected=[j for j in row[449:500] if labels.get(j) in (2,3)]
        if protected:
            dm,dj=margin_gradient(rounded[i],q[i],hidden[i],docs[protected]-docs[row[500]])
            keep=dm>0
            gm.extend(dm[keep]); gj.extend(dj[keep])
    if not rm or not gm:
        raise ValueError("No judged fit pairs for repair and protection")
    return tuple(np.asarray(a) for a in (rm,rj,gm,gj))


def prepare(o):
    spec=importlib.util.spec_from_file_location("qat",LAB/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec); spec.loader.exec_module(qat)
    r=json.loads(o.recipe.read_text())
    s=r["requested_esci_split"]; name=r["model"]
    cfg=json.loads(Path("models.json").read_text())[name]
    opt=argparse.Namespace(cache=o.cache,model=name,threads=o.threads,esci_fit=s["fit"],esci_val=s["val"],
                           esci_test=s["test"],esci_offset=s["test_offset"])
    old,old_titles,d,original_truth,parts,pids=esci_inputs(opt,cfg,include_ids=True)
    fresh,titles,_,fresh_ids=sample(o.cache,s["fit"],s["val"],s["test"],test_offset=o.fresh_offset,return_ids=True)
    fresh=fresh["test"]; seen={normalized_query(q) for q in old}
    eligible=[i for i,q in enumerate(fresh["titles"]) if normalized_query(q) not in seen]
    picked=sorted(np.random.default_rng(546).choice(eligible,min(len(eligible),o.fresh_queries),replace=False))
    ids,union,added=join_index(pids,d,fresh_ids,titles,lambda t:encode(o.cache,name,cfg,t,False,48,o.threads,128,"esci-matched-union-vectors"))
    if any(getattr(o,key,None) is not None for key in ("teacher_progress","eviction_progress")):
        by_id=dict(zip(fresh_ids,titles))
        by_id.update(zip(pids,old_titles))
        o.catalog_titles=[by_id[j] for j in ids]
    del d
    levels=(1<<(r["bits"]-1))-1
    docs=qat.unit(qat.round_rows(union,levels))
    del union
    product_index={pid:i for i,pid in enumerate(ids)}
    original_truth=[{product_index[pids[j]]:v for j,v in row.items()} for row in original_truth]
    names={"fit":"fit","val":"val","test":"original"}
    q={v:[old[i] for i in parts[k]] for k,v in names.items()}
    y={v:[original_truth[i] for i in parts[k]] for k,v in names.items()}
    y_fresh=project_judgments(fresh,fresh_ids,ids)
    q["fresh"]=[fresh["titles"][i] for i in picked]
    y["fresh"]=[y_fresh[i] for i in picked]
    extra_fit=getattr(o,"extra_fit",0)
    if extra_fit:
        expanded,_,_,expanded_ids=sample(
            o.cache,s["fit"]+s["val"]+extra_fit,s["val"],s["test"],
            test_offset=s["test_offset"],return_ids=True)
        extra=expanded["fit"]
        occupied={normalized_query(t) for texts in q.values() for t in texts}
        selected=[i for i,t in enumerate(extra["titles"]) if normalized_query(t) not in occupied]
        if len(selected)>extra_fit:
            raise ValueError("Expanded fit sample has an unexpected overlap")
        labels=project_judgments(extra,expanded_ids,ids)
        q["extra_fit"]=[extra["titles"][i] for i in selected]
        y["extra_fit"]=[labels[i] for i in selected]
    folder=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    g,_,(gamma,beta)=model_info(ckpt,allow_zero=True)
    gamma_name,_=layer_norm_parameters(g)
    del g
    raw={}; hidden={}; trace_error={}
    for k,v in q.items():
        traced,hidden[k]=forward_raw(ckpt,tok,cfg,v,o.threads,return_normalized=True)
        raw[k]=forward_raw(ckpt,tok,cfg,v,o.threads)
        trace_error[k]=float(np.max(np.abs(traced-raw[k])))
        print(f"Trace {k}: {len(v)}",flush=True)
    return qat,docs,levels,q,y,ckpt,tok,cfg,gamma,beta,gamma_name,raw,hidden,trace_error,added


def run(o):
    qat,docs,levels,q,y,ckpt,tok,cfg,gamma,beta,gamma_name,raw,hidden,trace_error,added=prepare(o)
    rank=qat.score_ranks(raw["fit"],docs,levels,650)
    rounded=qat.round_rows(raw["fit"],levels)
    rm,rj,gm,gj=collect(rank,y["fit"],docs,rounded,qat.unit(rounded),hidden["fit"])
    support=np.argsort(-np.abs(np.mean(rj,axis=0)),kind="stable")
    baseline={k:qat.score_ranks(raw[k],docs,levels,500) for k in ("val","original","fresh")}
    vi=range(len(q["val"]))
    val_base=qat.measure(baseline["val"],y["val"],vi).mean(0)
    out={"scope":"On fit queries, linearize local cosine margins in the final LayerNorm scales and optimize hinge slack under a sparse L1 trust region. The constrained arm protects fit-only judged incumbent margins; the control does not constrain them. Rank coordinates on fit, choose budget/support on validation against identity, and test actual stored weights.",
         "catalog_size":len(docs),"fresh_only_titles":added,"learned_parameters":gamma_name,
         "fit_repair_pairs":len(rm),"fit_protected_margins":len(gm),"validation_queries":len(vi),
         "trace_to_uninstrumented_max_abs_errors":trace_error,
         "fit_rank_ranges":{"weaker_inside":[450,500],"exact_outside":[501,650],"protected_inside":[450,500]},
         "metric_names":["Exact recall@500","Substitute recall@500","judged nDCG@10","mean known Irrelevant in top500"],
         "methods":{},"held_out":{}}
    arms={k:{"identity":baseline[k]} for k in ("original","fresh")}
    for kind in ("unguarded","protected"):
        guarded=kind=="protected"
        if guarded:
            guards=(gm,gj)
        else:
            guards=(np.zeros(0),np.empty((0,rj.shape[1])))
        trials=[({"support":0,"l1_budget":0.,"delta":[0.]*4,"candidate_replacements":0},np.zeros_like(gamma))]
        for dim in (4,16,32):
            for budget in (.08,.16,.32):
                edit=fit_step(rm,rj,*guards,support[:dim],budget,.75)
                proposed=raw["val"]+hidden["val"]*edit
                ranked=qat.score_ranks(proposed,docs,levels,500)
                delta=qat.measure(ranked,y["val"],vi).mean(0)-val_base
                rep=sum(500-len(set(a)&set(b)) for a,b in zip(ranked,baseline["val"]))
                trials.append(({"support":dim,"l1_budget":budget,"delta":delta.tolist(),"candidate_replacements":rep},edit))
        best,edit=max((t for t in trials if t[0]["delta"][1]>=-.0025 and t[0]["delta"][2]>=-.0025
                                      and t[0]["delta"][3]<=0.),
                      key=lambda t:(t[0]["delta"][0],-t[0]["candidate_replacements"]))
        actual=(gamma+edit).astype(gamma.dtype)
        changed=np.flatnonzero(actual!=gamma)
        with tempfile.TemporaryDirectory(dir=o.cache) as td:
            path=Path(td)/"candidate.onnx"
            if len(changed):
                assert materialize(ckpt,path,actual,beta)==len(changed)
                for k in arms:
                    v=forward_raw(path,tok,cfg,q[k],o.threads)
                    arms[k][kind]=qat.score_ranks(v,docs,levels,500)
            else:
                for k in arms:
                    arms[k][kind]=baseline[k]
        floor_violations=int(np.sum(gj@edit<-.25*gm-1e-7))
        out["methods"][kind]={"validation_trials":[t[0] for t in trials],"chosen":best,
                              "predicted_guard_floor_violations":floor_violations,
                              "stored_edits":[{"tensor":gamma_name,"coordinate":int(j),"stored_delta":float(actual[j]-gamma[j])} for j in changed]}
        print(kind,best,flush=True)
    for key in arms:
        out["held_out"][key]={"queries":len(q[key]),"metrics":candidate_report(qat,arms[key],y[key],range(len(q[key])))}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--fresh-offset",type=int,default=5500)
    p.add_argument("--fresh-queries",type=int,default=96)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
