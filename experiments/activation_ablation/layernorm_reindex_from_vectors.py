"""Recover a query-side final LayerNorm edit on cached prequantized item vectors."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/"single_result_edit"))
from token_two_sided_eligibility import esci_inputs
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def reconstruct(unit_docs,gamma,beta,edited_gamma,edited_beta):
    """With mean-zero normalized token states, solve for each lost L2 norm."""
    g,b=np.asarray(gamma,dtype=np.float64),np.asarray(beta,dtype=np.float64)
    if np.any(g==0):
        raise ValueError("The norm recovery from the mean-zero constraint requires nonzero scales")
    right=np.sum(b/g)
    denom=np.sum(np.abs(b/g))
    condition=abs(right)/denom if denom else 0.
    if not np.isfinite(condition) or condition<1e-5:
        raise ValueError("The pretrained bias and scale do not identify a stable lost document norm")
    inv_norm=(np.asarray(unit_docs,dtype=np.float64)@(1/g))/right
    if np.any(~np.isfinite(inv_norm)) or np.any(inv_norm<=0):
        raise ValueError("Cached directions do not have positive recoverable norms")
    ratio=(np.asarray(edited_gamma,dtype=np.float64)-g)/g
    corrected=unit_docs*(1+ratio)+inv_norm[:,None]*(edited_beta-b-b*ratio)
    return (corrected/np.linalg.norm(corrected,axis=1,keepdims=True)).astype(np.float32),condition


def physical_checkpointed(path,tok,config,texts,threads,cache,unit):
    """Checkpoint complete title batches to avoid re-encoding after interruption."""
    digest=hashlib.sha256()
    for p in (path,tok):
        with p.open("rb") as f:
            digest.update(hashlib.file_digest(f,"sha256").digest())
    digest.update(json.dumps(config,sort_keys=True).encode())
    digest.update(f"{threads}:48:v1".encode())
    cache.mkdir(parents=True,exist_ok=True)
    parts=[]
    rebuilt=0
    size=48*40
    for start in range(0,len(texts),size):
        block=texts[start:start+size]
        block_digest=digest.copy()
        block_digest.update(json.dumps(block,ensure_ascii=False,separators=(",",":")).encode())
        p=cache/(block_digest.hexdigest()+".npy")
        if p.exists():
            part=np.load(p,allow_pickle=False)
        else:
            part=unit(forward_raw(path,tok,config,block,threads,batch_size=48))
            tmp=p.with_suffix(".partial.npy")
            np.save(tmp,part,allow_pickle=False)
            tmp.replace(p)
            rebuilt+=1
        if len(part)!=len(block):
            raise ValueError("Physical reindex checkpoint has the wrong block size")
        parts.append(part)
        print(f"Physical titles {min(start+size,len(texts))}/{len(texts)}",flush=True)
    return np.concatenate(parts),{"built_blocks":rebuilt,"reused_blocks":len(parts)-rebuilt}


def run(o):
    spec=importlib.util.spec_from_file_location("qat",LAB/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec); spec.loader.exec_module(qat)
    r=json.loads(o.recipe.read_text())
    name,split=r["model"],r["requested_esci_split"]
    cfg=json.loads(Path("models.json").read_text())[name]
    if name!="minilm" or cfg["pooling"]!="mean":
        raise ValueError("This replay only supports the pinned mean-pooled MiniLM recipe")
    args=argparse.Namespace(cache=o.cache,model=name,threads=o.threads,esci_fit=split["fit"],esci_val=split["val"],
                            esci_test=split["test"],esci_offset=split["test_offset"])
    q,titles,d,truth,groups=esci_inputs(args,cfg)
    folder=o.cache/"models"/(name+"-"+cfg["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    model,_,(gamma,beta)=model_info(ckpt,allow_zero=True)
    gname,bname=layer_norm_parameters(model)
    orig={gname:gamma,bname:beta}
    del model
    idx=groups["test"]; queries=[q[i] for i in idx]
    q0=forward_raw(ckpt,tok,cfg,queries,o.threads)
    levels=(1<<(r["bits"]-1))-1
    d0=qat.unit(qat.round_rows(d,levels))
    # The ordinary index is sorted by title length and embedded in 48-row batches.
    # Sample only complete groups so dynamic int8 padding does not confound the comparison.
    order=sorted(range(len(d)),key=lambda i:(len(titles[i]),i))
    runs=np.asarray(sorted(np.random.default_rng(3041).choice(len(d)//48,16,replace=False)))
    witness=np.concatenate([order[48*j:48*(j+1)] for j in runs])
    texts=[titles[j] for j in witness]
    dcfg={**cfg,"query_prefix":cfg["doc_prefix"]}
    base_title=qat.unit(forward_raw(ckpt,tok,dcfg,texts,o.threads,batch_size=48))
    np.testing.assert_allclose(d[witness],base_title,atol=1e-6,rtol=0.)
    ref=qat.score_ranks(q0,d0,levels,500)
    values=lambda ranks: np.column_stack((qat.measure(ranks,truth,idx),qat.graded_retrieval(ranks,truth,idx)))
    base=values(ref)
    bootstrap=np.random.default_rng(229).integers(len(idx),size=(1000,len(idx)))
    result={"scope":"Locked final LayerNorm ONNX edits. Edit query weights physically. Apply the exact mean-zero formula in real arithmetic to original unrounded normalized cached title vectors; validate against a fixed physical title sample. Full item index is reconstructed, not physically re-encoded.",
            "recipe":o.recipe.name,"mode":o.mode,"catalog_size":len(d),"test_queries":len(idx),
            "physical_title_sample":{"seed":3041,"batch_size":48,"documents":len(witness)},
            "metric_names":r["metrics"]+["judged nDCG@500"],"baseline":base.mean(0).tolist(),"families":{}}
    if o.full_physical:
        result["scope"]="Compare the reconstructed full item index with an independent complete physical ONNX item re-encoding. Query weights are physically edited in both arms."
    stored=r["float_and_quant_fit"][o.mode]["stored_edits"]
    for family in o.families:
        edits=stored if family=="both" else [e for e in stored if e["tensor"]==gname]
        dst={k:v.copy() for k,v in orig.items()}
        for e in edits:
            dst[e["tensor"]][e["coordinate"]]+=np.float32(e["stored_delta"])
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            patched=Path(tmp)/"variant.onnx"
            assert materialize(ckpt,patched,*dst.values())==len(edits)
            physical=qat.unit(forward_raw(patched,tok,dcfg,texts,o.threads,batch_size=48))
            q1=forward_raw(patched,tok,cfg,queries,o.threads)
            if o.full_physical:
                start=time.perf_counter()
                ordered_titles=[titles[j] for j in order]
                if o.progress_dir:
                    ordered,checkpointing=physical_checkpointed(patched,tok,dcfg,ordered_titles,o.threads,
                                                                o.progress_dir,qat.unit)
                else:
                    ordered=qat.unit(forward_raw(patched,tok,dcfg,ordered_titles,o.threads,batch_size=48))
                    checkpointing=None
                elapsed=time.perf_counter()-start
        predicted=np.empty_like(d)
        for start in range(0,len(d),2048):
            part,conditioning=reconstruct(d[start:start+2048],gamma,beta,dst[gname],dst[bname])
            predicted[start:start+len(part)]=part
        witness_diff=np.abs(physical-predicted[witness])
        # Check int8 bins, not only cosine similarity of reconstructed vectors.
        bins=lambda x: np.rint(x/(np.maximum(np.max(np.abs(x),axis=1,keepdims=True),1e-9)/levels))
        mismatches=np.any(bins(physical)!=bins(predicted[witness]),axis=1)
        if float(witness_diff.max())>1e-5 or np.count_nonzero(mismatches)>2:
            raise ValueError(f"Physical title replay failed ({float(witness_diff.max())}, {np.count_nonzero(mismatches)})")
        d1=qat.unit(qat.round_rows(predicted,levels))
        out={"stored_edits":len(edits),"norm_conditioning":conditioning,
             "physical_max_unrounded_abs_error":float(witness_diff.max()),
             "physical_int8_bin_rows_different":int(np.count_nonzero(mismatches)),"variants":{}}
        for side,qs,ds in (("query_only",q1,d0),("item_only",q0,d1),("both_sides",q1,d1)):
            ranked=qat.score_ranks(qs,ds,levels,500)
            changes=[500-len(set(x)&set(y)) for x,y in zip(ref,ranked)]
            diff=values(ranked)-base
            out["variants"][side]={"candidate_lists_changed":sum(x>0 for x in changes),
                                   "candidate_replacements":sum(changes),"delta":diff.mean(0).tolist(),
                                   "paired_interval":np.quantile(diff[bootstrap].mean(1),[.025,.975],axis=0).tolist()}
        if o.full_physical:
            dfull=np.empty_like(ordered); dfull[order]=ordered
            actual=qat.score_ranks(q1,qat.unit(qat.round_rows(dfull,levels)),levels,500)
            out["full_physical_confirmation"]={"documents":len(dfull),"reindex_seconds_this_invocation":elapsed,
                "int8_bin_rows_different":int(np.count_nonzero(np.any(bins(dfull)!=bins(predicted),axis=1))),
                "max_unrounded_abs_error":float(np.max(abs(dfull-predicted))),
                "identical_ordered_top500_queries":int(np.count_nonzero(np.all(actual==ranked,axis=1))),
                "identical_unordered_top500_queries":sum(set(a)==set(b) for a,b in zip(actual,ranked)),
                "physical_both_tower_delta":(values(actual)-base).mean(0).tolist()}
            if checkpointing is not None:
                out["full_physical_confirmation"]["checkpointing"]=checkpointing
        result["families"][family]=out
        print(family,json.dumps(out),flush=True)
    o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--mode",choices=("float_query_training","quantized_query_training"),default="float_query_training")
    p.add_argument("--families",nargs="+",choices=("both","scale_only"),default=("both","scale_only"))
    p.add_argument("--full-physical",action="store_true",help="Also rebuild the entire document index and compare exact rank IDs.")
    p.add_argument("--progress-dir",type=Path,help="Persist physical title blocks locally for restart.")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
