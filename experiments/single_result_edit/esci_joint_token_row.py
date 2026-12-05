"""Test one physical word-table scalar on two different fit queries."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from run import rank, stable_top
from token_embedding_edit import WORD, instrument
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank
from weight_edit import forward_raw


def run(o):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer
    exposure=json.loads(o.exposure.read_text())["results"]["all_boundary_fit"]
    eligible=[x for x in exposure["least_exposed_rows"] if x["fit_query_readers"]==2 and x["other_query_readers"]==0]
    [chosen]=eligible
    token=chosen["token_row"]
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    o.model="minilm"
    cfg=json.loads(Path("models.json").read_text())[o.model]
    q,titles,d,truth,groups=esci_inputs(o,cfg)
    folder=o.cache/"models"/("minilm-"+cfg["revision"][:8])
    ckpt,tk_path=folder/"model.onnx",folder/"tokenizer.json"
    tk=Tokenizer.from_file(str(tk_path))
    tk.enable_truncation(max_length=128)
    tokens=[tk.encode(cfg["query_prefix"]+query) for query in q]
    queries=[i for i,t in enumerate(tokens) if token in t.ids]
    assert len(queries)==2 and set(queries)<=set(groups["fit"])
    lev=127
    d=qat.unit(qat.round_rows(d,lev))
    raw=forward_raw(ckpt,tk_path,cfg,[q[i] for i in queries],o.threads)
    init_rank=qat.score_ranks(raw,d,lev,2000)
    picked=[]
    for r,i in zip(init_rank,queries):
        [best]=[int(j) for j in r[500:] if truth[i].get(int(j))==3][:1]
        picked.append((best,np.flatnonzero(r==best)[0].item()+1,d[best]-d[r[499]]))
    src=onnx.load(str(ckpt))
    init=next(w for w in src.graph.initializer if w.name==WORD)
    width=init.dims[1]
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=o.threads
    opt.inter_op_num_threads=1
    session=ort.InferenceSession(instrument(src,width).SerializeToString(),sess_options=opt,providers=["CPUExecutionProvider"])
    required={i.name for i in session.get_inputs()}

    def sim(i,variants):
        ti=tokens[i]
        ids=np.asarray(ti.ids,dtype=np.int64)
        mask=np.asarray(ti.attention_mask,dtype=np.int64)
        use=np.flatnonzero(ids==token)
        out=[]
        for at in range(0,len(variants),40):
            sub=variants[at:at+40]
            ids_batch=np.repeat(ids[None,:],len(sub),axis=0)
            mask_batch=np.repeat(mask[None,:],len(sub),axis=0)
            delta=np.zeros((len(sub),len(ids),width),np.float32)
            for k,(j,v) in enumerate(sub):
                delta[k,use,j]=v
            inputs={"input_ids":ids_batch,"attention_mask":mask_batch,
                    "token_type_ids":np.zeros_like(ids_batch),"edit_word_delta":delta}
            z=session.run(None,{k:v for k,v in inputs.items() if k in required})[0]
            out.append((z*mask_batch[:,:,None]).sum(1)/mask_batch.sum(1,keepdims=True))
        return np.vstack(out).astype(np.float32)

    steps=[(j,s*.0125) for s in (-1,1) for j in range(width)]
    slopes=[]; gaps=[]
    for i,(j,before,contrast) in zip(queries,picked):
        template=sim(i,steps)
        slope=(template[width:]-template[:width])@contrast/.025
        gap=float(sim(i,[(0,0.)])[0]@contrast)
        slopes.append(slope)
        gaps.append(gap)
    shortlisted=[]
    for j in range(width):
        for sign in (-1,1):
            estimates=[max(0.,-g/(sign*s[j])) if sign*s[j]>1e-8 else float("inf") for g,s in zip(gaps,slopes)]
            shortlisted.append((max(estimates),j,sign))
    directions=[(j,s) for h,j,s in sorted(shortlisted)[:o.shortlist] if np.isfinite(h)]
    grid=[(j,s*a) for j,s in directions for a in np.linspace(o.cap/o.doses,o.cap,o.doses)]
    passes=np.ones(len(grid),dtype=bool)
    if grid:
        for i,(doc,_,_) in zip(queries,picked):
            z=qat.unit(qat.round_rows(sim(i,grid),lev))
            passes &= np.asarray([rank(v@d.T,doc)<=500 for v in z])
    candidates=sorted((grid[k] for k in np.flatnonzero(passes)),key=lambda t:(abs(t[1]),t[0]))
    title_guard=None
    if o.title_guard and candidates:
        reader=[]
        for first in range(0,len(titles),256):
            batch=tk.encode_batch([cfg["doc_prefix"]+t for t in titles[first:first+256]])
            reader.extend(first+i for i,s in enumerate(batch) if token in s.ids)
        reference_cfg={**cfg,"query_prefix":cfg["doc_prefix"]}
        title_texts=[titles[i] for i in reader]
        d0=d.copy()
        d0[reader]=qat.unit(qat.round_rows(forward_raw(ckpt,tk_path,reference_cfg,title_texts,o.threads),lev))
        others=[s for i,s in enumerate(q) if i not in queries]
        untouched_vectors=qat.unit(qat.round_rows(forward_raw(ckpt,tk_path,cfg,others,o.threads),lev))
        baseline_score=untouched_vectors@d0.T
        baseline_sets=[set(stable_top(row,500)) for row in baseline_score]
        probes=[]
        original_table=onnx.numpy_helper.to_array(init).copy()
        for coord,amount in candidates:
            trial=onnx.ModelProto()
            trial.CopyFrom(src)
            w=next(t for t in trial.graph.initializer if t.name==WORD)
            table=original_table.copy()
            table[token,coord]+=np.float32(amount)
            w.CopyFrom(onnx.numpy_helper.from_array(table,WORD))
            with tempfile.TemporaryDirectory(dir=o.cache) as scratch:
                temp=Path(scratch)/"patched.onnx"
                onnx.save(trial,str(temp))
                after_query=qat.unit(qat.round_rows(forward_raw(temp,tk_path,cfg,[q[j] for j in queries],o.threads),lev))
                after_titles=qat.unit(qat.round_rows(forward_raw(temp,tk_path,reference_cfg,title_texts,o.threads),lev))
            updated=d0.copy()
            updated[reader]=after_titles
            target_ranks=[rank(a@updated.T,p[0]) for a,p in zip(after_query,picked)]
            score=baseline_score.copy()
            score[:,reader]=untouched_vectors@after_titles.T
            new_sets=[set(stable_top(row,500)) for row in score]
            probes.append({"coordinate":coord,"proposal_delta":float(amount),"target_ranks_after_reindex":target_ranks,
                           "other_query_top500_changes":sum(x!=y for x,y in zip(baseline_sets,new_sets)),
                           "other_candidates_replaced":sum(500-len(x&y) for x,y in zip(baseline_sets,new_sets))})
        passing=sorted((x for x in probes if max(x["target_ranks_after_reindex"])<=500),
                       key=lambda x:(x["other_query_top500_changes"],x["other_candidates_replaced"],abs(x["proposal_delta"]),x["coordinate"]))
        title_guard={"selector":"Require both targets after matched title re-encoding, then minimize number of other lists changed and total replacements.",
                     "indexed_title_readers":len(reader),"other_queries":len(others),"candidates":probes,
                     "matched_title_passes":len(passing),"selected":passing[0] if passing else None}
        candidates=[(x["coordinate"],x["proposal_delta"]) for x in passing]
    physical=None
    for coord,amount in candidates[:3]:
        # Materialize exactly one scalar, then test all original rows of relevance.
        table=onnx.numpy_helper.to_array(init).copy()
        old=table[token,coord].copy()
        table[token,coord]+=np.float32(amount)
        actual=float(table[token,coord]-old)
        init.CopyFrom(onnx.numpy_helper.from_array(table,WORD))
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            dst=Path(tmp)/"model.onnx"
            onnx.save(src,str(dst))
            new=forward_raw(dst,tk_path,cfg,[q[i] for i in queries],o.threads)
        pri=qat.score_ranks(new,d,lev,500)
        if not all(x[0] in r for x,r in zip(picked,pri)):
            table[token,coord]=old
            init.CopyFrom(onnx.numpy_helper.from_array(table,WORD))
            continue
        cross,ctok=assets(o.cache)
        outcomes=[]
        for i,j,b,after in zip(queries,picked,init_rank,pri):
            base=list(map(int,b[:500])); update=list(map(int,after)); ix=sorted(set(base)|set(update))
            scores,_=rerank([(q[i],titles[k]) for k in ix],cross,ctok,o.threads,want_hidden=False)
            by_id=dict(zip(ix,map(float,scores)))
            heads=[sorted(rows,key=lambda k:-by_id[k])[:10] for rows in (base,update)]
            item,before,_=j
            outcomes.append({"rank_before":before,"rank_after":update.index(item)+1,
                             "rerank_head_position":heads[1].index(item)+1 if item in heads[1] else None,
                             "known_exact_head":[sum(truth[i].get(k)==3 for k in h) for h in heads]})
        physical={"coordinate":[token,coord],"stored_delta":actual,"targets":outcomes}
        break
    out={"scope":"Fit only. Choose the lowest-exposure token row shared by two graded boundary-fit queries, preselect their closest judged Exact misses, screen same signed direction by both item margins, and physically test the bounded dose grid. All other sampled queries lack this row; indexed title exposure is separate.",
         "source_exposure":o.exposure.name,"row":chosen,"fit_baseline_target_ranks":[x[1] for x in picked],
         "shortlisted_directions":len(directions),"tested_grid_points":len(grid),"symbolic_both_passes":int(passes.sum()),
         "physical":physical}
    if title_guard is not None:
        out["title_guard"]=title_guard
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--exposure",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--shortlist",type=int,default=32)
    p.add_argument("--doses",type=int,default=12)
    p.add_argument("--cap",type=float,default=.75)
    p.add_argument("--title-guard",action="store_true",help="Physically replay all viable query doses with matched title re-encoding before selecting the least disruptive.")
    run(p.parse_args())
