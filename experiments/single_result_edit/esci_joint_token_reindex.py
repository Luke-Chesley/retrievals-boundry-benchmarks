"""Audit whether a jointly fitted lookup-row edit stays local when titles are re-encoded."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from run import rank, stable_top
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs
from weight_edit import forward_raw


def overlap(before,after):
    return sum(set(a)!=set(b) for a,b in zip(before,after))


def run(o):
    import onnx
    from tokenizers import Tokenizer
    evidence=json.loads(o.recipe.read_text())
    scalar=evidence["physical"]
    word,col=scalar["coordinate"]
    o.model="minilm"
    cfg=json.loads(Path("models.json").read_text())[o.model]
    spec=importlib.util.spec_from_file_location("qat_experiment",Path(__file__).resolve().parents[1]/"quantized_weight_edit"/"run.py")
    qat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qat)
    q,titles,d,truth,_=esci_inputs(o,cfg)
    folder=o.cache/"models"/("minilm-"+cfg["revision"][:8])
    ckpt,tk_path=folder/"model.onnx",folder/"tokenizer.json"
    tk=Tokenizer.from_file(str(tk_path))
    tk.enable_truncation(max_length=128)
    query_ids=[i for i,t in enumerate(tk.encode_batch([cfg["query_prefix"]+s for s in q])) if word in t.ids]
    assert len(query_ids)==len(scalar["targets"])
    readers=[]
    for offset in range(0,len(titles),256):
        batch=tk.encode_batch([cfg["doc_prefix"]+s for s in titles[offset:offset+256]])
        readers.extend(offset+i for i,t in enumerate(batch) if word in t.ids)
    before_queries=forward_raw(ckpt,tk_path,cfg,q,o.threads)
    model=onnx.load(str(ckpt))
    param=next(p for p in model.graph.initializer if p.name==WORD)
    weight=onnx.numpy_helper.to_array(param).copy()
    weight[word,col]+=np.float32(scalar["stored_delta"])
    param.CopyFrom(onnx.numpy_helper.from_array(weight,WORD))
    dc={**cfg,"query_prefix":cfg["doc_prefix"]}
    with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
        edited=Path(tmp)/"edited.onnx"
        onnx.save(model,str(edited))
        after_queries=forward_raw(edited,tk_path,cfg,q,o.threads)
        docs0=d.copy()
        docs1=d.copy()
        relevant_titles=[titles[j] for j in readers]
        docs0[readers]=qat.unit(forward_raw(ckpt,tk_path,dc,relevant_titles,o.threads))
        docs1[readers]=qat.unit(forward_raw(edited,tk_path,dc,relevant_titles,o.threads))
    def unit8(m):
        return qat.unit(qat.round_rows(m,127))
    base_idx=unit8(d)
    p0,p1=unit8(docs0),unit8(docs1)
    q0,q1=unit8(before_queries),unit8(after_queries)
    others=[i for i in range(len(q)) if i not in query_ids]
    qo=[qat.score_ranks(v[others],base_idx,None,500) for v in (q0,q1)]
    doc=[qat.score_ranks(q0[others],v,None,500) for v in (p0,p1)]
    before_scores=q0[others]@p0.T
    after_scores=q0[others]@p1.T
    outcomes=[]
    for i,event in zip(query_ids,scalar["targets"]):
        j=int(stable_top(q0[i]@base_idx.T,2000)[event["rank_before"]-1])
        assert truth[i].get(j)==3
        contexts=((q0[i],base_idx),(q1[i],base_idx),(q1[i],p0),(q1[i],p1))
        outcomes.append({"rank_before":event["rank_before"],"ranks":[rank(u@v.T,j) for u,v in contexts]})
    data={"scope":"Actual single-coordinate ONNX rewrite. Compare original and edited queries on the frozen cached index. Separately re-encode all title readers in matched batches and check the document-only effect on original query vectors. Both use row-rounded eight-bit serving embeddings.",
          "recipe":o.recipe.name,"edited_coordinate":[word,col],"total_queries":len(q),"target_queries":len(query_ids),
          "title_readers":len(readers),"other_queries":len(others),
          "query_only_other_embedding_rows_changed":int(np.count_nonzero(np.any(q0[others]!=q1[others],axis=1))),
          "query_only_other_top500_changes":overlap(*qo),
          "document_only_other_score_rows_changed":int(np.count_nonzero(np.any(before_scores!=after_scores,axis=1))),
          "document_only_other_top500_changes":overlap(*doc),
          "rank_contexts":["cached baseline","query-only cached index","edited query plus matched original titles","edited query plus matched edited titles"],
          "targets":outcomes}
    o.out.write_text(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(data),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
