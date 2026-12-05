"""Confirm candidate edit effects under FP32, with a fixed query sample and a stress cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np

from benchmark import download
from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG, MODEL, ENCODER_SHA, RANKER, RANKER_REV, assets, catalogue,
    check_asset, locked_weights, forward_raw, layer_norm_parameters, materialize, model_info, qat,
)
from experiments.quantized_weight_edit.esci_multilingual_reranker_batch_audit import FLOAT_SHA


def subsets(texts, known_int8, count):
    """Fixed hash sample plus all diagnosed changes, kept separate for interpretation."""
    if not 0 < count <= len(texts):
        raise ValueError("Invalid fixed sample size")
    ranks=sorted(range(len(texts)),key=lambda j:hashlib.sha256(
        ("esci-multilingual-fp32-head-v1:"+texts[j].casefold().strip()).encode()).digest())
    if known_int8["queries_scored"]!=len(texts):
        raise ValueError("Int8 audit ordinals are not full-cohort ordinals")
    stress={r["cohort_query_ordinal"]-1 for rows in known_int8["matched"]["changed_head_attribution"].values()
            for r in rows}
    if not all(0<=i<len(texts) for i in stress):
        raise ValueError("Invalid changed-head ordinal")
    return {"fixed_hash":sorted(ranks[:count]),"changed_int8_stress":sorted(stress)}


def aggregate(bundle, members):
    """Restore paired row order and compute only within-checkpoint grade changes."""
    if not members:
        return {"queries":0,"by_arm":{}}
    a=np.asarray(bundle["identity"],dtype=int)[members]
    boot=np.random.default_rng(431).integers(len(a),size=(2000,len(a)))
    stats={}
    for arm,r in bundle.items():
        b=np.asarray(r,dtype=int)[members]
        d=b[:,:2]-a[:,:2]
        stats[arm]={"known_exact":int(b[:,0].sum()),"known_irrelevant":int(b[:,1].sum()),
                    "net_grade_delta":d.sum(0).tolist(),"heads_changed":int(b[:,2].sum()),
                    "mean_delta_per_query":d.mean(0).tolist(),
                    "paired_interval":np.quantile(d[boot].mean(1),[.025,.975],axis=0).tolist()}
    return {"queries":len(a),"by_arm":stats}


def diagnostic_arms(bundle):
    """Only explain FP32 test rows with a known-grade difference; never tune on them."""
    base=np.asarray(bundle["identity"],dtype=int)[:,:2]
    return {j:[a for a,v in bundle.items() if list(v[j][:2])!=list(base[j])]
            for j in range(len(base)) if any(list(v[j][:2])!=list(base[j]) for v in bundle.values())}


def run(o):
    from fit_boundary_margin_lp import candidate_report
    from esci_matched_catalog import replay_fresh_heads
    record=json.loads(o.locked.read_text())
    full=json.loads(o.quantized_heads.read_text())
    if record["model"]!=CFG["id"] or record["revision"]!=CFG["revision"] or full["test"]!=record["test"]:
        raise ValueError("Incompatible locked candidate comparison")
    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    enc,tok=root/"model.onnx",root/"tokenizer.json"
    for f,sha in zip((enc,tok),ENCODER_SHA):
        check_asset(f,sha)
    m,p,(gamma,beta)=model_info(enc,allow_zero=True)
    tensor,_=layer_norm_parameters(m)
    del m,p
    weights=locked_weights(record,gamma,tensor)
    quant,cet=assets(o.cache)
    flt=quant.with_name("ranker-float.onnx")
    download(f"https://huggingface.co/{RANKER}/resolve/{RANKER_REV}/onnx/model.onnx",flt)
    check_asset(flt,FLOAT_SHA)
    diagnostic={}
    out={"scope":"Match the same frozen per-query candidate unions for both official mMARCO cross-encoder exports. The fixed-hash official test subset is chosen without rank or grade outcomes; the separate stress subset contains all queries with int8 head membership changes from a previously completed full audit. Stress rows are selected on observed int8 membership, not representative. No weight refitting or test label selection in the fixed subset.",
         "candidate_report":o.locked.name,"source_int8_heads":o.quantized_heads.name,
         "model":RANKER,"revision":RANKER_REV,"float_sha256":FLOAT_SHA,"by_locale":{}}
    for locale in ("es","jp"):
        q,docs,labels,_,titles=catalogue(o,locale)
        texts,truth=q["test"],labels["test"]
        ranks={"identity":qat.score_ranks(forward_raw(enc,tok,CFG,texts,o.threads),docs,127,500)}
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            path=Path(tmp)/"patch.onnx"
            for key,gamma_new in weights.items():
                if np.array_equal(gamma_new,gamma):
                    ranks["fit_"+key]=ranks["identity"]
                    continue
                assert materialize(enc,path,gamma_new,beta)==np.count_nonzero(gamma_new!=gamma)
                ranks["fit_"+key]=qat.score_ranks(forward_raw(path,tok,CFG,texts,o.threads),docs,127,500)
        if candidate_report(qat,ranks,truth,range(len(texts)))!=record["test"][locale]:
            raise ValueError("Candidate memberships or fixed index disagree with locked report")
        groups=subsets(texts,full["head_replay"][locale],o.sample)
        ix=sorted(set().union(*groups.values()))
        pos={j:i for i,j in enumerate(ix)}
        per={"queries_total":len(texts),"queries_scored":len(ix),"both_groups_overlap":
             len(set(groups["fixed_hash"])&set(groups["changed_int8_stress"])),"by_scorer":{}}
        cached={}
        for kind,ckpt in (("int8",quant),("float32",flt)):
            progress=o.cache/f"esci-multilingual-fp32-replay-{locale}-{kind}-{o.sample}.json"
            replay_fresh_heads(o.cache,o.threads,{k:v[ix] for k,v in ranks.items()},
                              [texts[j] for j in ix],titles,[truth[j] for j in ix],progress,
                              "locale_precision_"+locale+"_"+kind,False,(ckpt,cet))
            raw=json.loads(progress.read_text())["rows"]
            per["by_scorer"][kind]={k:aggregate(raw,[pos[j] for j in group]) for k,group in groups.items()}
            cached[kind]=raw
        if o.explain_grade_out:
            from esci_matched_catalog import explain_transition, prepare, rerank
            changes=diagnostic_arms(cached["float32"])
            diagnostic[locale]=[]
            if changes:
                runners={kind:prepare(ckpt,cet,o.threads,want_hidden=False) for kind,ckpt in (("int8",quant),("float32",flt))}
                for j,arm_names in changes.items():
                    i=ix[j]
                    slate={k:v[i] for k,v in ranks.items()}
                    items=sorted({int(x) for row in slate.values() for x in row})
                    pairs=[(texts[i],titles[x]) for x in items]
                    info={"cohort_query_ordinal":i+1,"fixed_hash":i in groups["fixed_hash"],
                          "changed_int8_stress":i in groups["changed_int8_stress"],"by_scorer":{}}
                    for kind,ckpt in (("int8",quant),("float32",flt)):
                        logits,_=rerank(pairs,ckpt,cet,o.threads,want_hidden=False,prepared=runners[kind])
                        shared=dict(zip(items,map(float,logits)))
                        base=list(map(int,slate["identity"]))
                        arms={}
                        for arm in arm_names:
                            edited=list(map(int,slate[arm]))
                            diff=explain_transition(base,edited,shared,truth[i])
                            d=[sum(x["grade"]==g for x in diff["arrivals"])-sum(x["grade"]==g for x in diff["departures"]) for g in (3,0)]
                            delta=(np.asarray(cached[kind][arm][j][:2])-np.asarray(cached[kind]["identity"][j][:2])).tolist()
                            if d!=delta or bool(diff["arrivals"])!=bool(cached[kind][arm][j][2]):
                                raise ValueError("Attribution differs from the checkpoint")
                            arms[arm]=diff
                        info["by_scorer"][kind]=arms
                    diagnostic[locale].append(info)
        out["by_locale"][locale]=per
    if o.explain_grade_out:
        if out!=json.loads(o.out.read_text()):
            raise ValueError("Replayed report differs from locked precision report")
        out={"scope":"Explain observed known-grade changes under FP32 on the fixed and stress rows. Reuse the common candidate union for both scorer exports. Selected on test outcomes for mechanism analysis only.",
             "precision_report":o.out.name,"by_locale":diagnostic}
        o.out=o.explain_grade_out
    temp=o.out.with_suffix(".tmp")
    temp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--sample",type=int,default=32)
    p.add_argument("--locked",type=Path,required=True)
    p.add_argument("--quantized-heads",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--explain-grade-out",type=Path,help="Verify the locked --out report and diagnose the rare FP32 known-grade changes")
    run(p.parse_args())
