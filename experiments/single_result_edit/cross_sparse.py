"""Exact attainable one-to-eight-byte repair bound for a local MiniLM inversion."""
import argparse
import json
from pathlib import Path
import numpy as np

from cross_encoder_weight import exact_affine, graph_run, out_table, pair_list, variants, weights
from semantic_relevance import sample
from semantic_verifier import unpack
from verifier_cache import assets, batches, BATCH, run as cached_run


def effective(pairs,H):
    out=np.empty_like(H)
    for g in batches(pairs):
        for start in range(0,len(g),BATCH):
            ix=g[start:start+BATCH]
            h=H[ix]
            lo=min(0.,float(h.min()));hi=max(0.,float(h.max()))
            s=np.float32((hi-lo)/255 if hi>lo else 1.)
            zero=int(np.clip(np.rint(-lo/s),0,255))
            out[ix]=(np.clip(np.rint(h/s+zero),0,255)-zero)*s
    return out


def main(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    path,tok=assets(o.cache)
    P,D,_=sample(o.cache,320,150,400,test_offset=650)
    m=onnx.load(str(path));w,b=weights(m)
    raw={p.name:to_array(p) for p in m.graph.initializer if p.name.startswith("classifier.weight")}
    old=raw["classifier.weight_quantized"].reshape(-1).astype(int)
    scale=float(raw["classifier.weight_scale"].item())
    C={}
    for k in ("fit","test"):
        L=P[k]["labels"]
        pair,i=pair_list(P[k],D)
        z,h=cached_run(pair,path,tok,o.threads,o.cache)
        C[k]=(pair,i,z,h,L)
    f,ix,z,h,L=C["fit"]
    (_,a,c,gap),_=variants(z,h,scale,L[L>=0],ix,255)
    X=effective(f,h)
    sensitivity=scale*(X[a]-X[c])
    signed=np.where(sensitivity>=0,255-old,-old)
    maxgain=signed*sensitivity
    order=np.argsort(-maxgain,kind="stable")
    result={"original_inversion":gap,"single_byte_max_gain":float(max(maxgain)),
            "needed_gain_with_buffer":gap+.003,"tests":{}}
    test=C["test"]
    for n in (1,2,4,8,16,32,64):
        room=float(maxgain[order[:n]].sum())
        if room<gap+.003:
            result["tests"][str(n)]={"feasible":False,"max_possible_target_gain":room}
            continue
        least=min(np.searchsorted(np.cumsum(maxgain[order[:n]]),gap+.003)+1,n)
        j=order[:least]
        steps=signed[j].copy()
        rest=gap+.003-float(np.dot(sensitivity[j[:-1]],steps[:-1]))
        steps[-1]=int(np.ceil(rest/abs(sensitivity[j[-1]]))*np.sign(sensitivity[j[-1]]))
        model=onnx.load(str(path))
        param=next(p for p in model.graph.initializer if p.name=="classifier.weight_quantized")
        new=to_array(param).copy()
        new.reshape(-1)[j]=old[j]+steps
        param.CopyFrom(from_array(new,param.name))
        got=graph_run(model,tok,f,o.threads)[0]
        tst=graph_run(model,tok,test[0],o.threads)[0]
        ww=w.copy();ww[j]+=steps*scale
        err=float(np.max(abs(tst-exact_affine(test[0],test[3],ww,b,scale))))
        if err>.06:
            raise ValueError("Unexpected exact replay error")
        result["tests"][str(n)]={"feasible":bool(got[a]>got[c]),"max_possible_target_gain":room,
            "parameters_changed":len(j),"channels_and_integer_steps":list(zip(j.tolist(),steps.tolist())),
            "correct_minus_wrong":float(got[a]-got[c]),"model_vs_exact_prediction_error":err,
            "other_test_queries":out_table(unpack(test[2],test[-1]),unpack(tst,test[-1]),test[-1])}
        print("budget",n,"flips",got[a]>got[c],flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/cross-sparse.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
