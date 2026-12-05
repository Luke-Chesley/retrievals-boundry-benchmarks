"""Transfer physical cutoff repairs across Spanish and Japanese ESCI, with fixed per-locale indexes."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np

from benchmark import download, encode
from semantic_relevance import sample
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info
from experiments.quantized_weight_edit import run as qat

MODEL = "multilingual-e5"
RANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RANKER_REV = "1427fd652930e4ba29e8149678df786c240d8825"
CFG = {"id":"intfloat/multilingual-e5-small","revision":"614241f622f53c4eeff9890bdc4f31cfecc418b3",
       "onnx":"onnx/model.onnx","query_prefix":"query: ","doc_prefix":"passage: ",
       "pooling":"mean","pad_token":"<pad>"}

ENCODER_SHA=("ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
             "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39")
RANKER_SHA=("6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
            "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626")


def check_asset(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError(f"Pinned asset hash mismatch: {path.name}")


def catalogue(o, locale):
    q,titles,dropped=sample(o.cache,288,96,192,locale=locale)
    order=sorted(range(len(titles)),key=lambda i:(len(titles[i]),i))
    parts=[encode(o.cache,MODEL,CFG,[titles[i] for i in order[k:k+2048]],False,64,o.threads,96,
                  "esci-multilingual-"+locale) for k in range(0,len(order),2048)]
    emb=np.empty((len(titles),parts[0].shape[1]),dtype=np.float32)
    emb[order]=np.concatenate(parts,axis=0)
    y={k:[{int(idx):int(g) for idx,g in zip(doc,grade) if g>=0}
          for doc,grade in zip(part["idx"],part["labels"])] for k,part in q.items()}
    return {k:v["titles"] for k,v in q.items()}, qat.unit(qat.round_rows(emb,127)), y, dropped, titles


def fit(o,ckpt,tok,gamma,beta,locale,data):
    from fit_boundary_margin_lp import fit_step
    from fit_expanded_cutoff_lp import all_targets
    from fit_refreshed_margin_lp import cutoff_negatives, linearize, pack

    texts,docs,labels,dropped,_=data
    fit_raw,hidden=forward_raw(ckpt,tok,CFG,texts["fit"],o.threads,return_normalized=True)
    val_raw,val_hidden=forward_raw(ckpt,tok,CFG,texts["val"],o.threads,return_normalized=True)
    raw_plain=forward_raw(ckpt,tok,CFG,texts["val"],o.threads)
    physical_trace_error=float(np.max(np.abs(raw_plain-val_raw)))
    fit_ranks=qat.score_ranks(fit_raw,docs,127,1000)
    targets=all_targets(fit_ranks,labels["fit"])
    if not targets:
        raise ValueError("Missing eligible fit pairs")
    repairs=pack(targets,cutoff_negatives(fit_ranks,targets))
    guards=[]
    for i,r in enumerate(fit_ranks):
        guarded=[int(j) for j in r[449:500] if labels["fit"][i].get(j) in (2,3)]
        if guarded:
            guards.append((i,guarded,int(r[500])))
    rm,rj=linearize(qat,fit_raw,hidden,docs,127,repairs)
    gm,gj=linearize(qat,fit_raw,hidden,docs,127,guards) if guards else (np.empty(0),np.empty((0,len(gamma))))
    gm,gj=gm[gm>0],gj[gm>0]
    b=qat.score_ranks(raw_plain,docs,127,500)
    bv=qat.measure(b,labels["val"],range(len(b)))
    def test(a):
        return {"delta":(qat.measure(a,labels["val"],range(len(b)))-bv).mean(0).tolist(),
                "candidate_replacements":sum(500-len(set(x)&set(y)) for x,y in zip(a,b))}
    def passes(r):
        e,s,h,i=r["delta"]
        return e>1e-12 and s>=-.0025 and h>=-.0025 and i<=1e-12
    support=np.argsort(-np.abs(rj.mean(0)),kind="stable")
    trials=[]
    for n in (16,32,64):
        for budget in (.08,.24,.48):
            delta=fit_step(rm,rj,gm,gj,support[:n],budget,.75,goal=1e-6)
            result=test(qat.score_ranks(val_raw+val_hidden*delta,docs,127,500))
            trials.append(({"width":n,"budget":budget,**result},delta))
    chosen,stored={"width":0,"budget":0,**test(b)},gamma
    checks=[]
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        fn=Path(td)/"model.onnx"
        seen=set()
        for r,d in sorted((x for x in trials if passes(x[0])),
                          key=lambda x:(-x[0]["delta"][0],x[0]["candidate_replacements"]))[:3]:
            v=(gamma+d).astype(gamma.dtype)
            if v.tobytes() in seen or not np.any(v!=gamma):
                continue
            seen.add(v.tobytes())
            assert materialize(ckpt,fn,v,beta)==np.count_nonzero(v!=gamma)
            checked=test(qat.score_ranks(forward_raw(fn,tok,CFG,texts["val"],o.threads),docs,127,500))
            checks.append({"width":r["width"],"budget":r["budget"],**checked})
            if passes(checked) and (-checked["delta"][0],checked["candidate_replacements"])<(
                                      -chosen["delta"][0],chosen["candidate_replacements"]):
                chosen,stored=checks[-1],v
    report={"fit_pairs":len(rm),"fit_queries_with_pairs":len(targets),"positive_fit_guards":len(gm),
            "trace_max_abs_error":physical_trace_error,"local_catalog_size":len(docs),
            "train_test_text_overlap_excluded_from_train":dropped,"fit_queries":len(fit_raw),
            "validation_queries":len(b),"trials":[r for r,_ in trials],"physical_validation":checks,
            "chosen":chosen}
    print(locale,report["chosen"],"fit pairs",len(rm),"nonzero",np.count_nonzero(stored!=gamma),flush=True)
    return report,stored


def locked_weights(out, gamma, tensor):
    stored={}
    for source,result in out["fit"].items():
        value=gamma.copy()
        for edit in result["stored_edits"]:
            if edit["tensor"]!=tensor:
                raise ValueError("Unexpected edited tensor")
            value[edit["coordinate"]]+=np.float32(edit["stored_delta"])
        stored[source]=value
    return stored


def assets(cache):
    root=cache/"models"/("ce-mmarco-"+RANKER_REV[:8])
    base=f"https://huggingface.co/{RANKER}/resolve/{RANKER_REV}/"
    model,tok=root/"ranker.onnx",root/"tokenizer.json"
    download(base+"onnx/model_quint8_avx2.onnx",model)
    download(base+"tokenizer.json",tok)
    check_asset(model,RANKER_SHA[0])
    check_asset(tok,RANKER_SHA[1])
    return model,tok


def head_sample(states):
    base=states["identity"]
    return np.flatnonzero(np.logical_or.reduce([np.any(x!=base,axis=1) for x in states.values()]))


def paired_head_changes(rows, picks, total):
    """Unscored queries have exactly identical ordered inputs, hence zero paired change."""
    n=len(picks)
    base=np.asarray(rows["identity"],dtype=int).reshape(n,3)
    bootstrap=np.random.default_rng(2027).integers(total,size=(2000,total))
    out={}
    for arm,entries in rows.items():
        current=np.asarray(entries,dtype=int).reshape(n,3)
        delta=np.zeros((total,2),dtype=int)
        delta[picks]=current[:,:2]-base[:,:2]
        overlap=delta[bootstrap].mean(1)
        out[arm]={"mean_delta_per_query":delta.mean(0).tolist(),
                  "net_known_grade_delta":delta.sum(0).tolist(),
                  "heads_changed":int(current[:,2].sum()),
                  "paired_interval":np.quantile(overlap,[.025,.975],axis=0).tolist()}
    return out


def run(o):
    from fit_boundary_margin_lp import candidate_report
    from esci_matched_catalog import replay_fresh_heads

    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=root/"model.onnx",root/"tokenizer.json"
    url=f"https://huggingface.co/{CFG['id']}/resolve/{CFG['revision']}/"
    download(url+CFG["onnx"],ckpt)
    download(url+"tokenizer.json",tok)
    check_asset(ckpt,ENCODER_SHA[0])
    check_asset(tok,ENCODER_SHA[1])
    if o.locale and not o.locked_report:
        raise ValueError("Locale selection is for locked head replays only")
    items={locale:catalogue(o,locale) for locale in ((o.locale,) if o.locale else ("es","jp"))}
    mdl,params,(gamma,beta)=model_info(ckpt,allow_zero=True)
    tensor,_=layer_norm_parameters(mdl)
    del mdl,params
    if o.locked_report:
        out=json.loads(o.locked_report.read_text())
        if out["model"]!=CFG["id"] or out["revision"]!=CFG["revision"]:
            raise ValueError("Locked report has different retrieval assets")
        stored=locked_weights(out,gamma,tensor)
        out["locked_candidate_report"]=o.locked_report.name
        out["head_replay"]={}
    else:
        fits,stored={},{}
        for key,item in items.items():
            info,stored[key]=fit(o,ckpt,tok,gamma,beta,key,item)
            fits[key]={**info,"stored_edits":[{"tensor":tensor,"coordinate":int(j),
                          "stored_delta":float(stored[key][j]-gamma[j])}
                         for j in np.flatnonzero(stored[key]!=gamma)]}
        out={"scope":"Two fixed title-only locale pools drawn from public ESCI small-version rows. Each pool includes the products judged for its 288 fit, 96 validation and 192 official test queries, for known judgment coverage; it is not a full commercial catalog. No test queries or their relevance grades select either physical patch. Compare identity, same-locale and cross-locale query-only patches on each official test split, using its unchanged int8 title index. Locale includes both language and different products/queries, so the comparison does not isolate language.",
             "model":CFG["id"],"revision":CFG["revision"],"fit":fits,"test":{}}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        path=Path(td)/"model.onnx"
        for locale,(texts,docs,labels,_,titles) in items.items():
            base=qat.score_ranks(forward_raw(ckpt,tok,CFG,texts["test"],o.threads),docs,127,500)
            result={"identity":base}
            for source,weights in stored.items():
                if np.array_equal(weights,gamma):
                    result["fit_"+source]=base
                else:
                    assert materialize(ckpt,path,weights,beta)==np.count_nonzero(weights!=gamma)
                    raw=forward_raw(path,tok,CFG,texts["test"],o.threads)
                    result["fit_"+source]=qat.score_ranks(raw,docs,127,500)
            stats=candidate_report(qat,result,labels["test"],range(len(base)))
            if o.locked_report:
                if stats!=out["test"][locale]:
                    raise ValueError("Physical candidate replay does not match locked results")
                which=head_sample(result)
                picks=np.arange(len(base)) if o.heads_all else which
                head={"model":RANKER,"revision":RANKER_REV,
                      "subset":"all" if o.heads_all else "changed ordered candidate list in any arm",
                      "queries_total":len(base),"queries_changed":len(which),"queries_scored":len(picks)}
                if len(picks):
                    progress=o.cache/f"esci-multilingual-head-{locale}-{'all' if o.heads_all else 'changed'}.json"
                    head["matched"]=replay_fresh_heads(o.cache,o.threads,{k:a[picks] for k,a in result.items()},
                                                      [texts["test"][i] for i in picks],titles,
                                                      [labels["test"][i] for i in picks],progress,
                                                      "esci_multilingual_"+locale,True,assets(o.cache))
                    rows=json.loads(progress.read_text())["rows"]
                else:
                    rows={k:[] for k in result}
                head["paired_change_full_cohort"]=paired_head_changes(rows,picks,len(base))
                out["head_replay"][locale]=head
            else:
                out["test"][locale]=stats
            print("test",locale,len(base),flush=True)
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--locked-report",type=Path,help="Replay matched multilingual heads without refitting")
    p.add_argument("--locale",choices=("es","jp"),help="Replay one locale with the same locked weight arms")
    p.add_argument("--heads-all",action="store_true",help="Score every query, including exactly unchanged candidates")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
