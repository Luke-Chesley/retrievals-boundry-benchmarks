"""Transfer fixed rerankers to a new domain and try a bounded cross-encoder."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from benchmark import BM25, bootstrap, download, encode
from expanded_data import load
from weight_edit import forward_raw, l2
from weight_lab import materialize_recipe, top500

MODELS=("bge","e5","bm25","minilm")
NAMES=("nfcorpus","scifact","arguana","fiqa")
CE_ID="cross-encoder/ms-marco-MiniLM-L6-v2"
CE_REV="233902d25c440f23af6f7d6e94d2946bac0bee0a"
CE_FILE="onnx/model_quint8_avx2.onnx"
SHORTLIST=40
TOKEN_LIMIT=192
K=60


def descending(x):
    return np.argsort(-x,axis=1,kind="stable")


def reciprocal(order,k=K):
    inv=np.zeros(order.shape,dtype=np.float64)
    np.put_along_axis(inv,order,np.broadcast_to(1/(k+np.arange(1,order.shape[1]+1)),order.shape),axis=1)
    return inv


def heads(rank, mini, lex):
    dense=descending(np.take_along_axis(mini,rank,axis=1))
    lexical=descending(np.take_along_axis(lex,rank,axis=1))
    first=np.broadcast_to(np.arange(rank.shape[1]),rank.shape)
    mix=reciprocal(dense)+reciprocal(lexical)
    return {name:np.take_along_axis(rank,row,axis=1) for name,row in
            (("retrieval",first),("minilm",dense),("bm25",lexical),("rrf2",descending(mix)),
             ("rrf3",descending(mix+reciprocal(first))))}


def metrics(rank, label, ideal_dcg, recall_denom):
    y=np.take_along_axis(label,rank,axis=1)
    gains=np.exp2(y[:,:10].astype(np.float64))-1
    return np.column_stack(((gains@(1/np.log2(np.arange(2,12))))/ideal_dcg,
                            (y>0).sum(1)/recall_denom,
                            (y[:,:10]>0).any(1)))


def stats(a,b):
    return {key:{"value":float(x.mean()),"baseline":float(z.mean()),"delta":float((x-z).mean()),
                 "ci":[float(c) for c in bootstrap(x-z,1234)]}
            for key,x,z in zip(("ndcg10","recall500","hit10"),a.T,b.T)}


def cohort(keys,limit):
    ranked=sorted(range(len(keys)),key=lambda i:hashlib.sha256(("cross-benchmark-v1:"+keys[i]).encode()).digest())
    return np.sort(ranked[:limit])


def ce_scores(cache,texts,docs,candidates,threads):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    h=hashlib.sha256((CE_REV+CE_FILE+str(TOKEN_LIMIT)).encode())
    for text,rank in zip(texts,candidates):
        h.update(hashlib.sha256(text.encode()).digest())
        for i in rank:
            h.update(hashlib.sha256(docs[i].encode()).digest())
    folder=cache/"models"/f"ce-minilm-{CE_REV[:8]}"
    f=folder/"scored"/(h.hexdigest()[:24]+".npy")
    if f.exists():
        score=np.load(f,allow_pickle=False)
        assert score.shape==candidates.shape
        return score
    url=f"https://huggingface.co/{CE_ID}/resolve/{CE_REV}/"
    onnx,tokpath=folder/"ranker.onnx",folder/"tokenizer.json"
    download(url+CE_FILE,onnx)
    download(url+"tokenizer.json",tokpath)
    opts=ort.SessionOptions(); opts.intra_op_num_threads=threads; opts.inter_op_num_threads=1
    runtime=ort.InferenceSession(str(onnx),sess_options=opts,providers=["CPUExecutionProvider"])
    tok=Tokenizer.from_file(str(tokpath))
    tok.enable_truncation(max_length=TOKEN_LIMIT,strategy="longest_first")
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    pairs=[(q,docs[i]) for q,rank in zip(texts,candidates) for i in rank]
    it=sorted(range(len(pairs)),key=lambda i:(len(pairs[i][0])+len(pairs[i][1]),i))
    result=np.zeros(len(pairs),np.float32)
    started=time.monotonic()
    f.parent.mkdir(exist_ok=True,parents=True)
    for block,begin in enumerate(range(0,len(it),1920)):
        indexes=it[begin:begin+1920]
        part=f.with_name(f"{f.stem}-{block:04d}.npy")
        if part.exists():
            cached=np.load(part,allow_pickle=False)
            assert cached.shape==(len(indexes),)
            result[indexes]=cached
            continue
        for at in range(0,len(indexes),48):
            ix=indexes[at:at+48]; pkts=tok.encode_batch([pairs[i] for i in ix])
            feed={"input_ids":np.array([x.ids for x in pkts],np.int64),
                  "attention_mask":np.array([x.attention_mask for x in pkts],np.int64),
                  "token_type_ids":np.array([x.type_ids for x in pkts],np.int64)}
            out=runtime.run(None,{i.name:feed[i.name] for i in runtime.get_inputs()})[0]
            result[ix]=out.reshape(-1)
        pending=part.with_suffix(".partial.npy")
        np.save(pending,result[indexes],allow_pickle=False)
        pending.replace(part)
        print(f"cross-encoder {begin+len(indexes)}/{len(it)} pairs ({time.monotonic()-started:.0f}s)",flush=True)
    result=result.reshape(candidates.shape)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite cross-encoder scores")
    f.parent.mkdir(exist_ok=True,parents=True)
    pending=f.with_suffix(".partial.npy")
    np.save(pending,result,allow_pickle=False)
    pending.replace(f)
    return result


def ranks_for(raw,docs,self_ids):
    scores=l2(raw)@docs.T
    rows=np.flatnonzero(self_ids>=0)
    scores[rows,self_ids[rows]]=-np.inf
    return top500(scores)


def one(name,models,o,config):
    ids,docs,queries,truth=load(o.cache,name)
    keys=sorted(q for q in truth if any(v>0 for v in truth[q].values()))
    texts=[queries[q] for q in keys]
    idx={k:i for i,k in enumerate(ids)}
    self_ids=np.array([idx.get(k,-1) if name=="arguana" else -1 for k in keys])
    label=np.zeros((len(keys),len(ids)),np.int8)
    for i,key in enumerate(keys):
        for d,g in truth[key].items():
            if d in idx:
                label[i,idx[d]]=g
    ideal=np.sort(label,axis=1)[:,-10:][:,::-1]
    den=np.maximum((np.exp2(ideal.astype(np.float64))-1)@(1/np.log2(np.arange(2,12))),1)
    recden=np.maximum((label>0).sum(1),1)
    opts=(48,o.threads,128,name)
    enc=lambda model,items,query:encode(o.cache,model,config[model],items,query,*opts)
    mini=enc("minilm",texts,True)@enc("minilm",docs,False).T
    lex=BM25(docs)(texts)
    report={"queries":len(keys),"corpus":len(ids),"identical_ids_excluded":int((self_ids>=0).sum()),
            "models":{}}
    for model in models:
        if model in ("bm25","minilm"):
            source=(lex if model=="bm25" else mini).copy()
            rows=np.flatnonzero(self_ids>=0)
            source[rows,self_ids[rows]]=-np.inf
            ranks=top500(source)
        else:
            dv=enc(model,docs,False)
            raw=enc(model,texts,True)
            ranks=ranks_for(raw,dv,self_ids)
        head=heads(ranks,mini,lex)
        evaluate=lambda y,ix:metrics(y,label[ix],den[ix],recden[ix])
        a=np.arange(len(keys))
        res={k:evaluate(v,a) for k,v in head.items() if model not in ("bm25","minilm") or k not in ("rrf3","retrieval")}
        row={"full":{k:stats(v,res["minilm"]) for k,v in res.items()}}
        learned_scores=None
        adaptive_report=o.out/"adaptive.json"
        if adaptive_report.exists() and model in ("bge","e5"):
            from ranker_adaptive import features
            r=json.loads(adaptive_report.read_text())
            weights=r["recipe"][r["winner"]]
            if weights is not None:
                x=features(ranks,mini,lex,texts)
                learned=np.take_along_axis(ranks,descending(x@np.asarray(weights)),axis=1)
                learned_scores=evaluate(learned,a)
                row["full"]["learned_fusion"]=stats(learned_scores,res["minilm"])
                row["learned_fusion_vs_rrf2"]=stats(learned_scores,res["rrf2"])
        if model=="e5" and name in ("arguana","fiqa") and not o.skip_edit:
            cfg=config[model]; folder=o.cache/"models"/(model+"-"+cfg["revision"][:8])
            old=json.loads(Path("results/weight_lab/distill/e5.json").read_text())
            ckpt=o.cache/"expansion-e5-previous-distill.onnx"
            if not ckpt.exists():
                materialize_recipe(o.cache,config,model,old,"set",ckpt)
            edited=forward_raw(ckpt,folder/"tokenizer.json",cfg,texts,o.threads)
            erank=ranks_for(edited,dv,self_ids)
            eh=heads(erank,mini,lex)
            row["earlier_distill"]={k:stats(evaluate(y,a),res[k]) for k,y in eh.items()}
        if model=="e5" and o.cross:
            ix=cohort(keys,o.cross_max)
            reference=o.cross_head
            h=head[reference][ix]
            top=h[:,:SHORTLIST]
            score=ce_scores(o.cache,[texts[i] for i in ix],docs,top,o.threads)
            crossed={}
            for cutoff in (10,20,40):
                subset=h[:,:cutoff]
                ce_order=descending(score[:,:cutoff])
                orig=np.broadcast_to(np.arange(cutoff),subset.shape)
                blend=descending(reciprocal(ce_order)+reciprocal(orig))
                def fill(order):
                    return np.concatenate((np.take_along_axis(subset,order,axis=1),h[:,cutoff:]),axis=1)
                crossed[f"ce{cutoff}"]=evaluate(fill(ce_order),ix)
                crossed[f"ce_rrf{cutoff}"]=evaluate(fill(blend),ix)
                judged=np.take_along_axis(label[ix],subset,axis=1)
                crossed[f"label_oracle{cutoff}"]=evaluate(fill(descending(judged)),ix)
            compared={"minilm":stats(res["minilm"][ix],res[reference][ix]),
                      "rrf3":stats(res["rrf3"][ix],res[reference][ix])}
            if learned_scores is not None:
                compared["learned_fusion"]=stats(learned_scores[ix],res[reference][ix])
            row["cross"]={"queries":len(ix),"query_ids":[keys[i] for i in ix],
                          "scored_pairs":int(len(ix)*SHORTLIST),"shortlist_source":reference,
                          f"vs_{reference}":{**compared,**{k:stats(v,res[reference][ix]) for k,v in crossed.items()}}}
            if reference!="rrf3":
                row["cross"]["vs_rrf3"]={**{k:stats(v,res["rrf3"][ix]) for k,v in crossed.items()},
                                           "rrf2":stats(res["rrf2"][ix],res["rrf3"][ix])}
            else:
                row["cross"]["vs_rrf3"]["rrf2"]=stats(res["rrf2"][ix],res["rrf3"][ix])
            if "learned_fusion" in compared:
                row["cross"]["vs_learned_fusion"]={k:stats(v,learned_scores[ix]) for k,v in crossed.items()}
        report["models"][model]=row
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/ranker_expansion"))
    p.add_argument("--datasets",nargs="+",choices=NAMES,default=("nfcorpus","scifact","arguana"))
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--tag",default="",help="Optional suffix for a partial or alternative report")
    p.add_argument("--cross",action="store_true")
    p.add_argument("--cross-head",choices=("rrf2","rrf3"),default="rrf2")
    p.add_argument("--cross-max",type=int,default=256)
    p.add_argument("--skip-edit",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if a.cross_max<=0:
        p.error("--cross-max must be positive")
    a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads(Path("models.json").read_text())
    for name in a.datasets:
        r=one(name,a.models,a,cfg)
        f=a.out/(name+("-cross" if a.cross else "")+a.tag+".json")
        f.write_text(json.dumps(r,indent=2)+"\n")
        print(name,f,flush=True)
