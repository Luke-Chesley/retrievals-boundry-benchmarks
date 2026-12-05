"""Separate query-side from title-side effects of a locked one-weight Spanish E5 repair."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from benchmark import download,encode
from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG,MODEL,ENCODER_SHA,RANKER,RANKER_REV,assets,catalogue,check_asset,qat,
    forward_raw,model_info,layer_norm_parameters,materialize,
)
from experiments.quantized_weight_edit.esci_multilingual_scalar_case import grade_counts,head,slate_scores,targets
from experiments.quantized_weight_edit.esci_multilingual_reranker_batch_audit import FLOAT_SHA


def cached_patch(cache,ckpt,tok,gamma,beta,tensor,edit):
    """Never allow a remote model to stand in for the physical patch."""
    fingerprint=hashlib.sha256(json.dumps([CFG["revision"],edit],sort_keys=True).encode()).hexdigest()[:16]
    key="multilingual-e5-es-scalar-"+fingerprint
    d=cache/"models"/(key+"-"+CFG["revision"][:8])
    d.mkdir(parents=True,exist_ok=True)
    patch,token=d/"model.onnx",d/"tokenizer.json"
    if edit["tensor"]!=tensor:
        raise ValueError("Wrong selected tensor")
    j=edit["coordinate"]
    new=gamma.copy()
    new[j]+=np.float32(edit["stored_delta"])
    if not patch.exists():
        interim=d/"model.tmp.onnx"
        assert materialize(ckpt,interim,new,beta)==1
        interim.replace(patch)
    if not token.exists():
        shutil.copyfile(tok,token)
    check_asset(token,ENCODER_SHA[1])
    m,p,(gamma_chk,beta_chk)=model_info(patch,allow_zero=True)
    if not np.array_equal(gamma_chk,new) or not np.array_equal(beta_chk,beta):
        raise ValueError("Cached physical checkpoint has different edits")
    del m,p
    return key,patch,token


def reindex(o,titles,key):
    """Match original 96-token, length-sorted, 64-row index build settings."""
    order=sorted(range(len(titles)),key=lambda i:(len(titles[i]),i))
    pieces=[]
    for start in range(0,len(order),2048):
        block=[titles[i] for i in order[start:start+2048]]
        pieces.append(encode(o.cache,key,CFG,block,False,64,o.threads,96,"esci-scalar-reindex-es"))
        print(f"Physical titles complete: {min(start+2048,len(order))}/{len(order)}",flush=True)
    emb=np.empty((len(order),pieces[0].shape[1]),np.float32)
    emb[order]=np.concatenate(pieces,axis=0)
    return qat.unit(qat.round_rows(emb,127))


def evaluate_towers(q0,q1,d0,d1,k=500):
    return {"identity":qat.score_ranks(q0,d0,127,k),
            "query_only":qat.score_ranks(q1,d0,127,k),
            "title_only":qat.score_ranks(q0,d1,127,k),
            "both":qat.score_ranks(q1,d1,127,k)}


def target_margins(q0,q1,d0,d1,target,incumbent,k=500):
    """Factor the target margin while fixing comparator identity, then check actual boundary."""
    index={"identity":(q0,d0),"query_only":(q1,d0),"title_only":(q0,d1),"both":(q1,d1)}
    scores={}
    for arm,(q,d) in index.items():
        row=(qat.unit(qat.round_rows(q,127))@d.T)[0]
        threshold=np.partition(row,len(row)-k)[len(row)-k]
        a,b=float(row[target]),float(row[incumbent])
        scores[arm]={"target_score":a,"fixed_incumbent_score":b,"actual_cutoff":float(threshold),
                     "fixed_margin":a-b,"margin_to_actual_cutoff":a-float(threshold)}
    m0,mq,md,mb=[scores[a]["fixed_margin"] for a in index]
    return {"by_arm":scores,"query_contribution":mq-m0,"title_contribution":md-m0,
            "interaction":mb-mq-md+m0,"both_minus_identity":mb-m0}

def run(o):
    from fit_boundary_margin_lp import candidate_report
    from verifier_cache import prepare
    rec=json.loads(o.locked.read_text())
    selected=rec["by_locale"]["es"]
    edit,target=selected["stored_edit"],selected["target"]
    if rec["revision"]!=CFG["revision"] or not edit or not target:
        raise ValueError("Expected the locked Spanish physical case")
    root=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=root/"model.onnx",root/"tokenizer.json"
    for f,sha in zip((ckpt,tok),ENCODER_SHA): check_asset(f,sha)
    mdl,pars,(gamma,beta)=model_info(ckpt,allow_zero=True)
    tensor,_=layer_norm_parameters(mdl)
    del mdl,pars
    key,patch,token=cached_patch(o.cache,ckpt,tok,gamma,beta,tensor,edit)
    q,d0,truth,_,titles=catalogue(o,"es")
    d1=reindex(o,titles,key)
    before=forward_raw(ckpt,tok,CFG,q["test"],o.threads)
    after=forward_raw(patch,token,CFG,q["test"],o.threads)
    result=evaluate_towers(before,after,d0,d1)
    metrics=candidate_report(qat,result,truth["test"],range(len(before)))
    if metrics["by_arm"]["query_only"]!=selected["unconditional_test_collateral"]["by_arm"]["patch"]:
        raise ValueError("The query-only physical benchmark did not reproduce")
    if o.head_out:
        from esci_matched_catalog import replay_fresh_heads
        quant,rtok=assets(o.cache)
        ranker=quant.with_name("ranker-float.onnx")
        download(f"https://huggingface.co/{RANKER}/resolve/{RANKER_REV}/onnx/model.onnx",ranker)
        check_asset(ranker,FLOAT_SHA)
        frozen=json.loads(o.out.read_text())
        if frozen["test_candidate_metrics"]!=metrics or frozen["stored_delta"]!=edit["stored_delta"]:
            raise ValueError("Candidate outcomes differ from locked four-arm report")
        progress=o.cache/"esci-multilingual-scalar-reindex-fp32-heads.json"
        heads=replay_fresh_heads(o.cache,o.threads,result,q["test"],titles,truth["test"],progress,
                                 "physical_towers_es_fp32",True,(ranker,rtok))
        head_out={"scope":"Same fixed 192 official Spanish queries and one common FP32 score union per query, no retuning. Head grades count known judgments only.",
                  "reindex_report":o.out.name,"reranker":RANKER,"revision":RANKER_REV,"fp32_sha256":FLOAT_SHA,
                  "head_replay":heads}
        temp=o.head_out.with_suffix(".tmp")
        temp.write_text(json.dumps(head_out,sort_keys=True,separators=(",",":"))+"\n")
        temp.replace(o.head_out)
        return
    o0=forward_raw(ckpt,tok,CFG,q["fit"],o.threads)
    r=qat.score_ranks(o0,d0,127,560)
    pos,i,product=targets(r,truth["fit"])[target["fit_case_order"]-1]
    if pos!=target["fit_batch_retrieval_rank"] or i+1!=target["fit_query_ordinal"]:
        raise ValueError("Fitted target differs from reviewed case")
    text=q["fit"][i]
    a=forward_raw(ckpt,tok,CFG,[text],o.threads)
    b=forward_raw(patch,token,CFG,[text],o.threads)
    cases=evaluate_towers(a,b,d0,d1,k=2000)
    candidate={k:v[0,:500] for k,v in cases.items()}
    quant,rtok=assets(o.cache)
    ranker=quant.with_name("ranker-float.onnx")
    download(f"https://huggingface.co/{RANKER}/resolve/{RANKER_REV}/onnx/model.onnx",ranker)
    check_asset(ranker,FLOAT_SHA)
    prepared=prepare(ranker,rtok,o.threads,want_hidden=False)
    scores=slate_scores(text,titles,candidate.values(),(ranker,rtok),o.threads,prepared)
    report_case={}
    for k,v in candidate.items():
        h=head(v,scores)
        first=cases[k][0].tolist()
        report_case[k]={"target_retrieval_rank_within_2000":first.index(product)+1 if product in first else None,
                        "target_final_rank":h.index(product)+1 if product in h else None,
                        "known_head_exact_substitute_irrelevant":grade_counts(h,truth["fit"][i])}
    if report_case["query_only"]["target_retrieval_rank_within_2000"]!=target["after_retrieval_rank"]:
        raise ValueError("Physical query-only fit rank disagrees with review")
    out={"scope":"Four physical 8-bit candidate comparisons: identity, same stored scalar on the query tower alone, on the full title index alone, and in both uses of the shared model. Frozen test query set for collateral; the single fitted target is scored using one FP32 reranker union. All titles rebuilt from the same cacheable length-sorted chunks and original tokenization settings.",
         "locked_case":o.locked.name,"coordinate":edit["coordinate"],"stored_delta":edit["stored_delta"],
         "edited_title_rows":int(np.sum(np.any(d0!=d1,axis=1))),"title_rows":len(titles),
         "test_candidate_metrics":metrics,"fitted_case":report_case,
         "fitted_fixed_comparator_margins":target_margins(a,b,d0,d1,product,int(candidate["identity"][499]))}
    temp=o.out.with_suffix(".tmp")
    temp.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--locked",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--head-out",type=Path,help="Reuse the existing --out as the locked candidate report and write official FP32 head comparisons here")
    run(p.parse_args())
