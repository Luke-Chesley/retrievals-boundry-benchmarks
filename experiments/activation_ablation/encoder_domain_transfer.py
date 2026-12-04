"""Transfer fixed E5 query-layer masks to non-shopping datasets without refitting."""
import argparse
import json
from pathlib import Path

import numpy as np

from encoder_layers import bypass, vectors
from benchmark import encode
from expanded_data import load
from ranker_expansion import metrics, stats
from weight_lab import top500


def run(o):
    import onnx
    from tokenizers import Tokenizer
    cfg=json.loads(Path("models.json").read_text())["e5"]
    folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
    path=folder/"model.onnx"
    tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    variants={}
    for l,kind in ((0,"block"),(5,"block"),(11,"block"),(11,"attention"),(11,"ffn")):
        if o.variants and f"{kind}:{l}" not in o.variants:
            continue
        m=onnx.load(str(path));bypass(m,l,kind)
        onnx.checker.check_model(m)
        variants[f"{kind}:{l}"]=m.SerializeToString()
    out=json.loads(o.out.read_text()) if o.out.exists() else {}
    for name in o.datasets:
        if name in out:
            continue
        ids,D,Q,labels=load(o.cache,name)
        keys=sorted(k for k in labels if any(v>0 for v in labels[k].values()))
        q=[Q[k] for k in keys]
        ix={d:i for i,d in enumerate(ids)}
        y=np.zeros((len(q),len(D)),np.int8)
        for i,k in enumerate(keys):
            for k,g in labels[k].items():
                if k in ix:
                    y[i,ix[k]]=g
        ideal=np.sort(y,axis=1)[:,-10:][:,::-1]
        den=np.maximum((np.exp2(ideal.astype(np.float64))-1)@(1/np.log2(np.arange(2,12))),1)
        recden=np.maximum((y>0).sum(1),1)
        dense=encode(o.cache,"e5",cfg,D,False,48,o.threads,128,name)
        ref=vectors(str(path),q,tok,cfg,o.threads)
        # Remove identical query/document IDs per convention only on ArguAna.
        self_ix=np.array([ix.get(k,-1) if name=="arguana" else -1 for k in keys])
        rows=np.flatnonzero(self_ix>=0)
        def retrieve(v):
            a=v@dense.T
            a[rows,self_ix[rows]]=-np.inf
            return top500(a)
        fixed=retrieve(ref)
        base=metrics(fixed,y,den,recden)
        result={}
        for k,g in variants.items():
            w=vectors(g,q,tok,cfg,o.threads)
            r=retrieve(w)
            numerical=metrics(r,y,den,recden)
            result[k]={"metrics":stats(numerical,base),
                       "candidate_overlap":float(np.mean([np.intersect1d(a,b).size/500 for a,b in zip(r,fixed)]))}
            print(name,k,flush=True)
        out[name]={"queries":len(q),"documents":len(D),"variants":result}
        o.out.parent.mkdir(exist_ok=True,parents=True)
        t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/e5-query-transfer.json"))
    p.add_argument("--datasets",nargs="+",choices=("nfcorpus","scifact","arguana","fiqa"),default=("nfcorpus","scifact","arguana"))
    p.add_argument("--variants",nargs="+",choices=("block:0","block:5","block:11","attention:11","ffn:11"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
