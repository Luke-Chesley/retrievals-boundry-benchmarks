"""Search one target-only float MiniLM word row against the fixed top-ten cutoff."""
import tempfile
from pathlib import Path

import numpy as np

from benchmark import download
from ranker_expansion import CE_ID, CE_REV
from reranker_float_control import FLOAT
from verifier_cache import TOKENS, run as rerank


def run(o, pairs, at, tokenizer, row, labels=None):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper
    from tokenizers import Tokenizer

    fpath = o.cache / "models" / f"ce-minilm-{CE_REV[:8]}" / "ranker-float.onnx"
    download(f"https://huggingface.co/{CE_ID}/resolve/{CE_REV}/onnx/model.onnx", fpath)
    source = onnx.load(str(fpath))
    model = onnx.ModelProto()
    model.CopyFrom(source)
    wp = next(p for p in source.graph.initializer if p.name == FLOAT)
    width = wp.dims[1]
    model.graph.input.append(helper.make_tensor_value_info("word_delta", TensorProto.FLOAT, ["proposals","time",width]))
    for i,n in enumerate(model.graph.node):
        if n.op_type=="Gather" and n.input[0]==FLOAT:
            name=n.output[0]
            n.output[0]=name+"_original"
            model.graph.node.insert(i+1,helper.make_node("Add",[n.output[0],"word_delta"],[name]))
            break
    else:
        raise ValueError("Float word-table Gather was not found")
    onnx.checker.check_model(model)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=o.threads
    opts.inter_op_num_threads=1
    s=ort.InferenceSession(model.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    tk=Tokenizer.from_file(str(tokenizer))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    e=tk.encode(*pairs[at])
    where=np.flatnonzero(np.asarray(e.ids)==row)
    if not len(where):
        return {"skip":"Selected word row was truncated by the 96-token serving budget"}

    base,_=rerank(pairs,fpath,tokenizer,o.threads,want_hidden=False)
    ids=np.argsort(-base,kind="stable")
    before=int(np.where(ids==at)[0][0]+1)
    cutoff=float(base[ids[10 if o.demote else 9]])
    if o.demote and before>10:
        return {"skip":"The frozen quantized target was not in the float top ten","float_rank":before}
    if not o.demote and before<=10:
        return {"skip":"The frozen quantized target is already in the float top ten","float_rank":before}

    def evaluate(specs):
        margins=[]
        for start in range(0,len(specs),32):
            seq=specs[start:start+32]
            n=len(seq)
            a={k:np.repeat(np.asarray([v],dtype=np.int64),n,axis=0)
               for k,v in [("input_ids",e.ids),("token_type_ids",e.type_ids),("attention_mask",e.attention_mask)]}
            delta=np.zeros((n,len(e.ids),width),dtype=np.float32)
            for i,entry in enumerate(seq):
                changes = entry if isinstance(entry,list) else [entry]
                for col,step in changes:
                    delta[i,where,col]=step
            a["word_delta"]=delta
            y=s.run(["logits"],{i.name:a[i.name] for i in s.get_inputs()})[0].reshape(-1)
            margins.extend(float(cutoff-v if o.demote else v-cutoff) for v in y)
        return margins

    directions=[(col,step) for col in range(width) for step in (-.125,.125)]
    first=list(zip(evaluate(directions),directions))
    best={}
    for margin,(c,v) in sorted(first,reverse=True):
        best.setdefault(c,np.sign(v))
    proposals=[(c,float(sign*v)) for c,sign in list(best.items())[:16] for v in (.125,.25,.5,.75)]
    tested=list(zip(evaluate(proposals),proposals))
    ordered=sorted(tested,key=lambda x:(x[0]<=0,abs(x[1][1]) if x[0]>0 else -x[0],-x[0],x[1]))
    old=onnx.numpy_helper.to_array(wp).copy()
    out={"row":row,"initial_rank":before,"original_target_minus_cutoff":float(base[at]-cutoff),
         "screen_columns":width,"proposal_count":len(proposals),"serving_tokens":TOKENS,
         "selection":"Screen signed 0.125 perturbations, refine 16 distinct columns at bounded sizes, prefer a crossing then smaller magnitude.",
         "physical":[]}
    def physical(changes):
        with tempfile.TemporaryDirectory(dir=o.cache) as temp:
            f=Path(temp)/"edited.onnx"
            edit=onnx.ModelProto()
            edit.CopyFrom(source)
            weight=next(x for x in edit.graph.initializer if x.name==FLOAT)
            arr=old.copy()
            for col,v in changes:
                arr[row,col]+=np.float32(v)
            weight.CopyFrom(onnx.numpy_helper.from_array(arr,FLOAT))
            onnx.save(edit,str(f))
            logits,_=rerank(pairs,f,tokenizer,o.threads,want_hidden=False)
        ranks=np.argsort(-logits,kind="stable")
        metrics={}
        if not o.demote and labels is not None:
            for name,grade in (("Exact",3),("Irrelevant",0)):
                metrics[f"{name}_top10_before"]=sum(labels[j]==grade for j in ids[:10])
                metrics[f"{name}_top10_after"]=sum(labels[j]==grade for j in ranks[:10])
        return {"weights":[[row,col,float(arr[row,col]-old[row,col])] for col,_ in changes],
                "actual_margin":float(cutoff-logits[at] if o.demote else logits[at]-cutoff),
                "actual_rank":int(np.where(ranks==at)[0][0]+1),
                "other_scores_changed":int(np.count_nonzero(np.delete(logits!=base,at))),**metrics}

    for margin,(col,v) in ordered[:4]:
        record=physical([(col,v)])
        _,_,step=record.pop("weights")[0]
        out["physical"].append({"parameter":[row,col],"stored_delta":step,"predicted_margin":margin,**record})

    if o.float_beam:
        amps={}
        for margin,(col,v) in sorted(tested,reverse=True):
            amps.setdefault(col,v)
        pool=list(amps.items())[:max(10,o.float_beam_max)]
        if o.float_beam_max != 8:
            out["beam_maximum_parameters"]=o.float_beam_max
        beam=[(-float("inf"),tuple())]
        out["same_row_float_beam"]=[]
        for k in range(1,min(o.float_beam_max,len(pool))+1):
            choices=set()
            for _,set0 in beam:
                used={x[0] for x in set0}
                choices.update(tuple(sorted((*set0,(col,v)))) for col,v in pool if col not in used)
            options=sorted(choices)
            ranks=list(zip(evaluate([list(opt) for opt in options]),options))
            beam=sorted(ranks,key=lambda x:(-x[0],x[1]))[:3]
            if k in {2,4,8,o.float_beam_max}:
                margin,selected=beam[0]
                out["same_row_float_beam"].append({"parameters":k,"proposals_checked":len(options),
                                                   "predicted_margin":margin,**physical(selected)})
    if o.float_prune_from:
        import itertools
        import json
        result=json.loads(o.float_prune_from.read_text())["float_search"]
        seed=next(r for r in result["same_row_float_beam"] if r["actual_rank"]>10)
        if {r[0] for r in seed["weights"]}!={row}:
            raise ValueError("The candidate support must use the same local title row")
        support=[(c,v) for _,c,v in seed["weights"]]
        subsets=[list(changes) for k in range(len(support)+1) for changes in itertools.combinations(support,k)]
        margins=evaluate(subsets)
        best_by_count={}
        for margin,combo in zip(margins,subsets):
            k=len(combo)
            if k not in best_by_count or margin>best_by_count[k][0]:
                best_by_count[k]=(margin,combo)
        passes=[k for k,(margin,_) in best_by_count.items() if margin>0]
        refined=[]
        for k in sorted(passes):
            margin,changes=best_by_count[k]
            if not changes:
                continue
            scaling=np.linspace(.1,1.,19)
            proposals=[[(c,v*float(f)) for c,v in changes] for f in scaling]
            g=evaluate(proposals)
            chosen=min((i for i,z in enumerate(g) if z>0),key=lambda i:scaling[i])
            refined.append({"parameters":k,"amplitude_scale":float(scaling[chosen]),
                            "predicted_margin":g[chosen],**physical(proposals[chosen])})
            if len(refined)==2:
                break
        out["float_subset_prune"]={"source":o.float_prune_from.name,"candidate_support":support,
                                   "subsets_checked":len(subsets),
                                   "best_subset_margin_by_count":{str(k):v[0] for k,v in best_by_count.items()},
                                   "passing_support_sizes":sorted(passes),"physical":refined}
    return out
