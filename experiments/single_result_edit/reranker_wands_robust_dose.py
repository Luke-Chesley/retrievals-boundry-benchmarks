"""Choose one quantized byte dose jointly for several wording contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from reranker_token_edit import BYTE, SCALE, instrument
from run import stable_top
from semantic_relevance import normalized_query
from verifier_cache import TOKENS, assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def run(o):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer

    q,titles,_,rel,_,_=data(o.cache)
    queries,docs=wands_embeddings(o.cache,q,titles,o.threads)
    ordered=sorted((i for i,s in enumerate(q) if held_out(s)),
                   key=lambda i:hashlib.sha256(("rerank-independent-v1:"+normalized_query(q[i])).encode()).digest())
    scores=queries[ordered]@docs.T
    i=[i for i,s in zip(ordered,scores) if any(rel[i].get(int(k))==0 for k in stable_top(s,10))][2]
    ids=stable_top(queries[i]@docs.T,500)
    text=q[i]
    ce,tok=assets(o.cache)
    original,_=rerank([(text,titles[k]) for k in ids],ce,tok,o.threads,want_hidden=False)
    at=int([z for z in stable_top(original,10) if rel[i].get(int(ids[z]))==0][-1])
    a=json.loads(o.source.read_text())["dose_sweep"]
    row,col=a["parameter"]
    comparator=a["best_absolute_steps"][0]["stored_integer_step"]
    source=onnx.load(str(ce))
    params={v.name:onnx.numpy_helper.to_array(v) for v in source.graph.initializer if v.name in (BYTE,SCALE)}
    table=params[BYTE]
    width=table.shape[1]
    scale=float(params[SCALE].item())
    original_byte=int(table[row,col])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=o.threads
    opts.inter_op_num_threads=1
    session=ort.InferenceSession(instrument(source,width).SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    rt=Tokenizer.from_file(str(tok))
    rt.enable_truncation(max_length=TOKENS,strategy="longest_first")
    train={"original":text,"question_mark":text+"?","show_me":"show me "+text}
    test={"terminal_period":text+".","quoted":'"'+text+'"',"please_find":"please find "+text,
          "i_need":"I need "+text,"search_for":"search for "+text,"looking_for":"looking for "+text}
    legal=list(range(-original_byte,256-original_byte))
    dispatch = sorted(set(o.joint_steps or [1]))
    signed=[(c, sign*step) for step in dispatch for c in range(width) for sign in (-1,1)
            if 0<=int(table[row,c])+sign*step<=255]
    proposals=signed if o.joint_coordinates else [(col,d) for d in legal if d!=0]
    summary={}
    aggregate={}
    for name,s in {**train,**test}.items():
        pairs=[(s,titles[k]) for k in ids]
        readers=tuple(k for k,item in enumerate(rt.encode_batch(pairs)) if row in item.ids)
        if readers!=(at,):
            summary[name]={"skip":"Not a singleton row reader", "row_readers":len(readers)}
            continue
        baseline,_=rerank(pairs,ce,tok,o.threads,want_hidden=False,isolate_indices=readers)
        order=stable_top(baseline,len(baseline))
        target_rank=int(np.flatnonzero(order==at)[0])+1
        threshold=float(np.sort(np.delete(baseline,at))[-10])
        if target_rank<=10:
            # For demotion, the largest remaining ten must all outrank target.
            assert threshold == float(baseline[order[10]])
        encoded=rt.encode(*pairs[at])
        ids0=np.asarray([encoded.ids],np.int64)
        locations=np.flatnonzero(ids0[0]==row)
        delta=np.zeros((1,ids0.shape[1],width),np.float32)
        input_arrays={"input_ids":ids0,"token_type_ids":np.asarray([encoded.type_ids],np.int64),
              "attention_mask":np.asarray([encoded.attention_mask],np.int64),"word_byte_delta":delta}
        feed={v.name:input_arrays[v.name] for v in session.get_inputs()}
        trial={}
        if name in train:
            for c,d in proposals:
                delta[0,locations,c]=np.float32(scale*d)
                score=float(session.run(["logits"],feed)[0].reshape(-1)[0])
                trial[c,d]=threshold-score
                delta[0,locations,c]=0.
        aggregate[name]=(pairs,baseline,threshold,trial)
        summary[name]={"original_rank":target_rank,"original_margin":float(threshold-baseline[at]),
                       "fitting":name in train, "passing_doses":sum(v>0 for v in trial.values()) if name in train else None}

    if not all(k in aggregate for k in train):
        raise ValueError("All predefined fit strings must use the row uniquely on the frozen list")
    feasible=[p for p in proposals if all(aggregate[k][3][p]>0 for k in train)]
    chosen=min(feasible,key=lambda p:(abs(p[1]),-min(aggregate[k][3][p] for k in train),p)) if feasible else None
    chosen_col,chosen_step=chosen if chosen is not None else (col,None)

    for treatment,c,step in [("minimal_original_edit",col,comparator),("joint_fit_choice",chosen_col,chosen_step)]:
        if step is None:
            continue
        m=onnx.ModelProto()
        m.CopyFrom(source)
        w=next(v for v in m.graph.initializer if v.name==BYTE)
        edit=table.copy()
        edit[row,c]=int(table[row,c])+step
        w.CopyFrom(onnx.numpy_helper.from_array(edit,BYTE))
        with tempfile.TemporaryDirectory(dir=o.cache) as folder:
            dst=Path(folder)/"physical.onnx"
            onnx.save(m,str(dst))
            for name,(pairs,baseline,threshold,_) in aggregate.items():
                score,_=rerank([pairs[at]],dst,tok,o.threads,want_hidden=False)
                current=baseline.copy()
                current[at]=score[0]
                order=stable_top(current,len(current))
                k=int(np.flatnonzero(order==at)[0])+1
                summary[name][treatment]={"rank":k,"below_cutoff":k>10,"target_margin":float(threshold-current[at]),
                                          "other_scores_changed":int(np.count_nonzero(np.delete(current!=baseline,at)))}
    scope="One previously chosen coordinate"
    if o.joint_coordinates:
        scope=("Both signs of each tested stored step on all legal columns of the preselected title row"
               if o.joint_steps else "Both signs of one stored step on all legal columns of the preselected title row")
    out={"parameter":[row,chosen_col],"legal_stored_values":len(legal),"joint_passing_doses":len(feasible),"joint_step":chosen_step,
         "original_min_step":comparator,"fit_minimum_margin":min(aggregate[k][3][chosen] for k in train) if chosen is not None else None,
         "scope":scope+"; design original, terminal question mark, and 'show me' prompts. Six separate wording controls do not influence the dose choice. Fixed 500 products, no retriever or verified paraphrase labels.",
         "cases":summary}
    if o.joint_coordinates:
        out["legal_signed_coordinates"]=len(signed)
        out["original_parameter"]=[row,col]
        if o.joint_steps:
            out["candidate_steps"] = dispatch
            out["joint_passing_count_per_step"] = {str(step):sum(abs(d)==step for _,d in feasible) for step in dispatch}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--source",type=Path,default=Path("experiments/single_result_edit/wands-reranker-enriched-dose-2.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-robust-dose-2.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--joint-coordinates",action="store_true")
    p.add_argument("--joint-steps",type=int,choices=range(1,256),action="append")
    run(p.parse_args())
