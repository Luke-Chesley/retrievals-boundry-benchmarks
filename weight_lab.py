"""Search real query-tower weight edits with a frozen index and separate fit/validation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark import bootstrap, dataset, encode
from retriever_adapter import select_queries
from weight_edit import BIAS, DATA, MODELS, WEIGHT, forward_raw, l2, model_info, split

PRE = "/encoder/layer.11/output/Add_output_0"
DENSE = "encoder.layer.11.output.dense.bias"
NEURONS = "/encoder/layer.11/intermediate/intermediate_act_fn/Mul_1_output_0"
METRICS = ("set_gain500", "recall500", "ndcg10", "downstream_ndcg10")
EPS = 1e-12


def top500(scores):
    """Exact deterministic top 500, without sorting the entire FiQA index."""
    k = 500
    ids = np.argpartition(-scores, k-1, axis=1)[:, :k]
    vals = np.take_along_axis(scores, ids, axis=1)
    cut = vals.min(axis=1)
    # A tie spanning the cutoff needs the same corpus-ID fallback as stable sorting.
    for i in np.flatnonzero((scores == cut[:, None]).sum(axis=1) > (vals == cut[:, None]).sum(axis=1)):
        ids[i] = np.argsort(-scores[i], kind="stable")[:k]
    vals = np.take_along_axis(scores, ids, axis=1)
    return np.take_along_axis(ids, np.lexsort((ids, -vals), axis=1), axis=1)


def evaluate(raw, b, which):
    indexes = top500(l2(raw) @ b["doc"].T)
    y = np.take_along_axis(b["labels"][which], indexes, 1)
    gain = np.exp2(y.astype(np.float32)) - 1
    d = 1/np.log2(np.arange(2,12))
    side = np.take_along_axis(b["side"][which], indexes, 1)
    reordered = np.argsort(-side, axis=1, kind="stable")[:, :10]
    return np.column_stack((gain.sum(1)/b["set_denom"][which],
                            (y > 0).sum(1)/b["rec_denom"][which],
                            (gain[:, :10]@d)/b["rank_denom"][which],
                            (np.take_along_axis(gain,reordered,1)@d)/b["rank_denom"][which]))


def inspect(path):
    m, params, (g,b) = model_info(path)
    node, = [n for n in m.graph.node if n.op_type == "MatMul" and n.input[0] == NEURONS]
    import onnx
    mat = onnx.numpy_helper.to_array(params[node.input[1]]).copy()
    assert mat.shape == (1536, 384)
    rng = np.random.default_rng(912)
    biggest = np.argsort(-np.linalg.norm(mat,axis=1),kind="stable")[:96]
    random = rng.choice(np.setdiff1d(np.arange(len(mat)),biggest),96,replace=False)
    return m, params, g, b, node.input[1], mat, np.sort(np.r_[biggest,random])


def trace(path, tokpath, cfg, texts, threads, cache, channels):
    """Cache tokens just before final LayerNorm and subsampled last FFN neurons."""
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer
    signature = hashlib.sha256(path.read_bytes())
    signature.update(json.dumps([cfg, texts, channels.tolist()]).encode())
    target = cache / ("lab-trace-"+signature.hexdigest()[:24]+".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as z:
            return tuple(z[x] for x in ("r","a","lengths"))
    m = onnx.load(str(path))
    m.graph.ClearField("output")
    for name, width in [(PRE,384),(NEURONS,1536)]:
        m.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[None,None,width]))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=threads
    opts.inter_op_num_threads=1
    runtime=ort.InferenceSession(m.SerializeToString(),opts,providers=["CPUExecutionProvider"])
    tok=Tokenizer.from_file(str(tokpath))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"),pad_token="[PAD]")
    rs, ac, lengths = [], [], []
    for i in range(0,len(texts),32):
        batch=tok.encode_batch([cfg["query_prefix"]+s for s in texts[i:i+32]])
        ids=np.array([t.ids for t in batch],dtype=np.int64)
        mask=np.array([t.attention_mask for t in batch],dtype=np.int64)
        feed={"input_ids":ids,"attention_mask":mask,"token_type_ids":np.zeros_like(ids)}
        r,a=runtime.run([PRE,NEURONS],{x.name:feed[x.name] for x in runtime.get_inputs()})
        keep = mask.astype(bool)
        if cfg["pooling"] == "cls":
            keep[:,1:] = False
        rs.append(r[keep]); ac.append(a[keep][:,channels])
        lengths.extend(keep.sum(1))
    packed=(np.concatenate(rs),np.concatenate(ac),np.asarray(lengths))
    tmp=target.with_suffix(".partial.npz")
    np.savez(tmp,**dict(zip(("r","a","lengths"),packed)))
    tmp.replace(target)
    return packed


def normalized(r):
    c=r-r.mean(axis=1,keepdims=True)
    s=np.sqrt((c*c).mean(axis=1,keepdims=True)+EPS)
    return c/s,s


def pool(rows,lengths):
    starts=np.r_[0,np.cumsum(lengths)[:-1]]
    return (np.add.reduceat(rows,starts,axis=0)/lengths[:,None]).astype(np.float32)


def bundle(cache, base, cfg, name, threads, *, fit_test=True):
    ids, corpus, queries, train, test, _ = dataset(cache,name)
    tr, te=select_queries(queries,train,test,1200,1234)
    fit,val=split(tr)
    names=(tr+te) if fit_test else te
    texts=[queries[k] for k in names]
    doc=encode(cache,base,cfg[base],corpus,False,48 if name=="fiqa" else 40,threads,128,name)
    mini=cfg["minilm"]
    minid=encode(cache,"minilm",mini,corpus,False,48 if name=="fiqa" else 40,threads,128,name)
    miniq=encode(cache,"minilm",mini,texts,True,40,threads,128,name)
    dmap={k:i for i,k in enumerate(ids)}
    lab=np.zeros((len(names),len(ids)),np.int8)
    for i,q in enumerate(names):
        for d,v in (test if q in test else train)[q].items():
            if d in dmap:
                lab[i,dmap[d]]=v
    # Grades are non-negative and small. Find the ideal 500 without sorting the corpus.
    counts=np.column_stack([(lab==g).sum(1) for g in [3,2,1]])
    if lab.max()>3:
        raise ValueError("Extend grade support")
    counts500=np.minimum(counts,np.maximum(500-np.c_[np.zeros(len(lab),dtype=int), counts[:,:2].cumsum(1)],0))
    discounts=np.r_[0,(1/np.log2(np.arange(2,12))).cumsum()]
    boundaries=np.c_[np.zeros(len(lab),dtype=int),np.minimum(counts.cumsum(1),10)]
    return dict(doc=doc, side=miniq@minid.T, labels=lab, texts=texts, names=names,
                fit=np.flatnonzero([n in fit for n in names]), val=np.flatnonzero([n in val for n in names]),
                test=np.flatnonzero([n in test for n in names]),
                set_denom=np.maximum(counts500@[7,3,1],1),rec_denom=np.maximum(counts.sum(1),1),
                rank_denom=np.maximum(np.diff(discounts[boundaries],axis=1)@[7,3,1],1))


def row_edits(channels, factors, mat):
    idx=np.flatnonzero(factors)
    return channels[idx], mat[channels[idx]] * factors[idx,None]


def replay(bundle, which, g, b, mat, channels, edit):
    g1=g+edit.get("g",0); b1=b+edit.get("b",0)
    if not ({"r","f","pl"} & edit.keys()):
        return bundle["norm"][which]*g1+b1
    r,a,lengths=bundle["trace"]
    mask=np.isin(np.repeat(np.arange(len(lengths)),lengths),which)
    r=r[mask].copy()
    if "r" in edit:
        r+=edit["r"]
    if "f" in edit:
        ix=np.flatnonzero(edit["f"])
        r+=a[mask][:,ix]@(mat[channels[ix]]*edit["f"][ix,None])
    if "pl" in edit:
        r+=(a[mask]@edit["pl"])@edit["pr"]
    return pool(normalized(r)[0],lengths[which])*g1+b1


def fit_pairs(B, g, b):
    """One vector per active fit query and objective; per-query normalized contributions."""
    q=B["norm"]*g+b
    D=B["doc"]
    H=q[B["fit"]]
    S=l2(H)@D.T
    orders=np.argsort(-S,axis=1,kind="stable")[:,:2000]
    out={k:[] for k in ("boundary","head","blend")}; hubs=[]
    for qi,s,o in zip(B["fit"],S,orders):
        grades=B["labels"][qi]
        bad=o[:100][grades[o[:100]]==0]
        hubs.extend(bad[:12])
        for obj,p0,p1,n0,n1 in [("boundary",500,2000,300,500),("head",10,200,0,10)]:
            # Positive-minus-negative means. Tail negatives are kept close to
            # the relevant item's score where possible, rather than global random negatives.
            pos=o[p0:p1][grades[o[p0:p1]]>0][:12]
            vectors=[]; deficits=[]
            for p in pos:
                neg=o[n0:n1][grades[o[n0:n1]]<grades[p]][-12:]
                if len(neg):
                    vectors.append((D[p]-D[neg].mean(0))* (1+.25*(int(grades[p])-1)))
                    deficits.append(float(s[neg].mean()-s[p]))
            if vectors:
                row=(qi,np.mean(vectors,0),float(np.clip(np.mean(deficits)+.01,.005,.12)))
                out[obj].append(row)
                out["blend"].append(row)
    ids, counts=np.unique(hubs,return_counts=True)
    if not len(ids):
        raise ValueError("No fit-query hubs")
    strongest=np.argsort(-counts,kind="stable")[:32]
    return out,np.average(D[ids[strongest]],axis=0,weights=counts[strongest])


def ffn_slope(B, rows, g, mat, channels):
    """Exact local derivative of pair-dot margin wrt per-neuron output row scale."""
    ix=np.array([t[0] for t in rows]); d=np.stack([t[1] for t in rows])
    r,a,lengths=B["trace"]
    u,s=normalized(r)
    starts=np.r_[0,np.cumsum(lengths)[:-1]]
    slopes=[]
    for i,v in zip(ix,d):
        lo,hi=starts[i],starts[i]+lengths[i]
        h=u[lo:hi]; w=v*g
        tangent=(w-w.mean()-h*(h@w)[:,None]/len(w))/s[lo:hi]
        slopes.append(((tangent@mat[channels].T)*a[lo:hi]).mean(0))
    return np.asarray(slopes)


def menu_for(bundles,g,b,mat,channels,prior):
    menu={"frozen":{}, "prior": {"b":prior-b}, "prior_half":{"b":.5*(prior-b)}}
    samples={name:fit_pairs(B,g,b) for name,B in bundles.items()}
    norm=float(np.mean([np.linalg.norm(B["norm"][B["fit"]]*g+b,axis=1).mean() for B in bundles.values()]))
    residual=float(np.mean([np.sqrt((B["trace"][0]**2).mean()) for B in bundles.values()]))
    hub=l2(np.mean([x[1] for x in samples.values()],axis=0))
    for alpha in (.03,.08,.16):
        menu[f"dehub_bias_{alpha}"]={"b":-alpha*norm*hub}
    for power in (.15,.4,.75):
        var=np.mean([np.var(B["doc"],0) for B in bundles.values()],0)
        scale=np.clip((np.median(var)/np.maximum(var,EPS))**power,.65,1.55)
        menu[f"variance_balance_{power}"]={"g":g*(scale-1),"b":b*(scale-1)}
    for obj in ("boundary","head","blend"):
        xs=[]; ys=[]; derivatives=[]
        for name,B in bundles.items():
            rows=samples[name][0][obj]
            if not rows:
                continue
            h=B["norm"][[i for i,_,_ in rows]]
            v=np.stack([x for _,x,_ in rows])
            scale=np.sqrt(len(rows))
            target=np.array([y for _,_,y in rows])
            xs.append(np.concatenate([v*h,v],axis=1)/scale)
            ys.append(target/scale)
            derivatives.append(ffn_slope(B,rows,g,mat,channels)/scale)
        if not xs:
            continue
        x,y,f=np.concatenate(xs),np.concatenate(ys),np.concatenate(derivatives)
        X=x.astype(np.float64)
        gram=X.T@X
        for strength in (1.,10.):
            reg=strength*np.trace(gram)/len(gram)
            coef=np.linalg.solve(gram+reg*np.eye(len(gram)),X.T@y).astype(np.float32)
            for sparse in (False,True):
                c=coef.copy()
                if sparse:
                    c[np.argsort(-abs(c),kind="stable")[48:]]=0
                for a in (.35,1.,2.):
                    menu[f"affine_{obj}_l{strength:g}_{'48' if sparse else 'full'}_{a:g}"]={"g":a*c[:len(g)],"b":a*c[len(g):]}
        # Pre-LN shift changes the effective correction based on query/token statistics.
        d=np.float32((x[:,len(g):].T@y)) * g
        d=l2(d-d.mean())*np.sqrt(len(d))*residual
        for a in (.03,.1,.25):
            menu[f"residual_{obj}_{a}"]={"r":a*d}
        signed=np.asarray(f.T@y)
        for n in (8,32):
            ranks=np.argsort(-abs(signed),kind="stable")[:n]
            for a in (.25,.75):
                factors=np.zeros(len(channels),np.float32); factors[ranks]=np.sign(signed[ranks])*a
                menu[f"neuron_{obj}_{n}_{a}"]={"f":factors}
            ranks=np.argsort(signed,kind="stable")[:n]
            factors=np.zeros(len(channels),np.float32); factors[ranks]=-1
            menu[f"ablate_{obj}_{n}"]={"f":factors}
    return menu


def write_checkpoint(path, target, edit, channels):
    import onnx
    m,p,g,b,matkey,mat,_=inspect(path)
    updates={}
    for k,key in (("g",WEIGHT),("b",BIAS),("r",DENSE)):
        if k in edit:
            updates[key]=onnx.numpy_helper.to_array(p[key])+edit[k]
    if "f" in edit:
        ix,delta=row_edits(channels, edit["f"],mat)
        mat[ix]+=delta
        updates[matkey]=mat
    if "pl" in edit:
        mat[channels]+=edit["pl"]@edit["pr"]
        updates[matkey]=mat
    count={}
    for key,v in updates.items():
        old=onnx.numpy_helper.to_array(p[key])
        count[key]=int((old!=v).sum())
        p[key].CopyFrom(onnx.numpy_helper.from_array(v.astype(old.dtype),key))
    original=onnx.load(str(path))
    keep=lambda graph: list(graph.node)
    assert keep(original.graph)==keep(m.graph)
    assert [p.SerializeToString() for p in original.graph.initializer if p.name not in updates]==[
           p.SerializeToString() for p in m.graph.initializer if p.name not in updates]
    onnx.checker.check_model(m)
    onnx.save(m,str(target))
    return count


def record(y,baseline):
    delta=y-baseline
    return {k:dict(frozen=float(base.mean()),value=float(out.mean()),delta=float(d.mean()),
                   ci=[float(x) for x in bootstrap(d,1234)])
            for k,base,out,d in zip(METRICS,baseline.T,y.T,delta.T)}


def run(base,cfg,opts):
    folder=opts.cache/"models"/(base+"-"+cfg[base]["revision"][:8])
    path,tok=folder/"model.onnx",folder/"tokenizer.json"
    from benchmark import download
    url=f"https://huggingface.co/{cfg[base]['id']}/resolve/{cfg[base]['revision']}/"
    download(url+cfg[base]["onnx"],path)
    download(url+"tokenizer.json",tok)
    _,_,g,b,_,mat,channels=inspect(path)
    prior=json.loads(Path("results/weight_edit/metrics.json").read_text())[base]
    prior=np.array(prior["outcomes"][prior["winner"]]["beta"],np.float32)
    bundles={}
    for name in DATA:
        B=bundle(opts.cache,base,cfg,name,opts.threads)
        B["trace"]=trace(path,tok,cfg[base],B["texts"],opts.threads,opts.cache,channels)
        r,_,lengths=B["trace"]
        B["norm"]=pool(normalized(r)[0],lengths)
        expected=np.load(opts.cache/f"weight-edit-raw-{name}-{base}.npy",allow_pickle=False) if (
            opts.cache/f"weight-edit-raw-{name}-{base}.npy").exists() else forward_raw(
                path,tok,cfg[base],B["texts"],opts.threads)
        np.testing.assert_allclose(B["norm"]*g+b,expected,atol=2e-5,rtol=2e-5)
        bundles[name]=B
    menu=menu_for(bundles,g,b,mat,channels,prior)
    if opts.projection:
        from weight_projection import projection_menu
        menu.update(projection_menu(bundles,g,b))
    if opts.distill:
        from weight_distill import distill_menu
        menu.update(distill_menu(bundles,g,b))
    def score(edit,part):
        return {n:evaluate(replay(B,B[part],g,b,mat,channels,edit),B,B[part]) for n,B in bundles.items()}
    def average(scores):
        return np.mean([v.mean(0) for v in scores.values()],axis=0)
    control=average(score({},"val"))
    val={key:average(score(edit,"val"))-control for key,edit in menu.items()}
    def choose(objective):
        # Zero outcome is always available (prevents forcing a noisy winner).
        if objective=="set":
            eligible=[k for k,x in val.items() if x[2]>=-.005 and x[3]>=-.001]
            return max(eligible,key=lambda k:val[k][0])
        eligible=[k for k,x in val.items() if x[0]>=-.0025 and x[2]>=-.005]
        return max(eligible,key=lambda k:(val[k][3],val[k][0]))
    # Blend strong, different families using only validation, then reapply gates.
    def blend(a,z,w):
        return {key:(a.get(key,z.get(key)) if key=="pr" else (1-w)*a.get(key,0)+w*z.get(key,0)) for key in a.keys()|z.keys()}
    short=list(dict.fromkeys(max((k for k in menu if k.startswith(prefix)),key=go)
               for prefix in ("affine_","neuron_","residual_","dehub_","variance_","prior")
               for go in (lambda k:val[k][0], lambda k:val[k][3])))
    if opts.projection:
        short += list(dict.fromkeys(max((k for k in menu if k.startswith("projection_")),key=go)
                      for go in (lambda k:val[k][0],lambda k:val[k][3])))
    if opts.distill:
        short += list(dict.fromkeys(max((k for k in menu if k.startswith("distill_")),key=go)
                      for go in (lambda k:val[k][0],lambda k:val[k][3])))
    for i,left in enumerate(short):
        for right in short[i+1:]:
            if left.split("_")[0]==right.split("_")[0]:
                continue
            key=f"blend:{left}+{right}"
            menu[key]=blend(menu[left],menu[right],.5)
            val[key]=average(score(menu[key],"val"))-control
    winners={t:choose(t) for t in ("set","downstream")}
    # Family champions remain diagnostic; no test data feeds any selection.
    baseline=score({},"test")
    finalists=list(dict.fromkeys(list(winners.values())+["prior", "prior_half"]+[
            max((k for k in menu if k.startswith(p)), key=lambda k:val[k][0]) for p in
            ("affine_","residual_","neuron_","ablate_","dehub_","variance_") +
            (("projection_",) if opts.projection else ()) + (("distill_",) if opts.distill else ())]))
    documented={}
    for k in finalists:
        edit=menu[k]
        outcomes=score(edit,"test")
        row={"edit":{p:v.tolist() for p,v in edit.items()},"test":{n:record(y,baseline[n]) for n,y in outcomes.items()}}
        if k in winners.values() or k in ("prior","prior_half"):
            ckpt=opts.cache/f"lab-{base}-{opts.out.name}-{len(documented)}.onnx"
            row["checkpoint_values_changed"]=write_checkpoint(path,ckpt,edit,channels)
            row["checkpoint_file"]=ckpt.name
            row["replay_error"]={}
            for n,B in bundles.items():
                which=B["test"]
                raw=forward_raw(ckpt,tok,cfg[base],[B["texts"][i] for i in which],opts.threads)
                fast=replay(B,which,g,b,mat,channels,edit)
                np.testing.assert_allclose(raw,fast,atol=3e-5,rtol=3e-5)
                actual=evaluate(raw,B,which)
                np.testing.assert_allclose(actual.mean(0),evaluate(fast,B,which).mean(0),atol=.0005,rtol=0)
                row["test"][n]=record(actual,baseline[n])
                row["replay_error"][n]=float(np.max(abs(raw-fast)))
        documented[k]=row
    return dict(winners=winners,values=dict(zip(METRICS,control.tolist())), channels=channels.tolist(),
                results=documented,validation={k:v.tolist() for k,v in val.items()},n={
                n:{x:len(B[x]) for x in ("fit","val","test")} for n,B in bundles.items()})


def materialize_recipe(cache, config, base, report, selection, target):
    """Recreate a published winner from a pinned checkpoint and JSON recipe."""
    cfg=config[base]
    model=cache/"models"/(base+"-"+cfg["revision"][:8])/"model.onnx"
    from benchmark import download
    download(f"https://huggingface.co/{cfg['id']}/resolve/{cfg['revision']}/{cfg['onnx']}",model)
    recipe=report["results"][report["winners"].get(selection,selection)]["edit"]
    target.parent.mkdir(exist_ok=True,parents=True)
    return write_checkpoint(model,target,{k:np.asarray(v,np.float32) for k,v in recipe.items()},
                            np.asarray(report["channels"],dtype=int))


def transfer(opts,cfg,base,results):
    # The same checkpoint often appears in several experiment families. Cache
    # only exact physical ONNX replays, pinned test IDs, inputs and code.
    import hashlib
    B=bundle(opts.cache,base,cfg,"fiqa",opts.threads,fit_test=False)
    which=B["test"]
    folder=opts.cache/"models"/(base+"-"+cfg[base]["revision"][:8])
    tok=folder/"tokenizer.json"
    context=hashlib.sha256(json.dumps({"benchmark":"FiQA transfer v1","base":base,
                "model_cfg":cfg,"queries":B["names"]},sort_keys=True).encode())
    for src in (Path(__file__),opts.cache/"fiqa.zip",tok):
        with src.open("rb") as f:
            context.update(hashlib.file_digest(f,"sha256").digest())
    scores_dir=opts.cache/"fiqa-physical-replays"
    scores_dir.mkdir(exist_ok=True,parents=True)
    def physical(path):
        h=context.copy()
        with path.open("rb") as f:
            h.update(hashlib.file_digest(f,"sha256").digest())
        f=scores_dir/(h.hexdigest()+".npy")
        if f.exists():
            saved=np.load(f,allow_pickle=False)
            if saved.shape[0]!=len(which) or not np.isfinite(saved).all():
                raise ValueError("Unexpected cached physical metrics")
            return saved
        raw=forward_raw(path,tok,cfg[base],B["texts"],opts.threads)
        values=evaluate(raw,B,which)
        p=f.with_suffix(".partial.npy")
        np.save(p,values,allow_pickle=False);p.replace(f)
        return values
    baseline=physical(folder/"model.onnx")
    out={}
    diagnostics=[k for k in results["results"] if k.startswith(("projection_","distill_"))]
    for k in dict.fromkeys(list(results["winners"].values())+["prior","prior_half"]+diagnostics):
        row=results["results"][k]
        key=hashlib.sha256(k.encode()).hexdigest()[:16]
        path=opts.cache/row.get("checkpoint_file",f"lab-{base}-{opts.out.name}-{key}.onnx")
        if not path.exists():
            materialize_recipe(opts.cache,cfg,base,results,k,path)
        out[k]=record(physical(path),baseline)
    return dict(test_queries=len(which),results=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/weight_lab"))
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--transfer",action="store_true")
    p.add_argument("--projection",action="store_true")
    p.add_argument("--distill",action="store_true")
    p.add_argument("--materialize",type=Path,help="Write an ONNX checkpoint from the existing --out JSON")
    p.add_argument("--selection",default="set",help="Use set, downstream, prior, or a documented variant")
    o=p.parse_args()
    o.out.mkdir(exist_ok=True,parents=True)
    config=json.loads(Path("models.json").read_text())
    if o.materialize:
        if not o.model or o.transfer:
            p.error("--materialize requires --model and cannot be combined with --transfer")
        doc=json.loads((o.out/(o.model+".json")).read_text())
        print(materialize_recipe(o.cache,config,o.model,doc,o.selection,o.materialize))
        raise SystemExit
    for model in (o.model,) if o.model else MODELS:
        file=o.out/(model+("-fiqa" if o.transfer else "")+".json")
        data=transfer(o,config,model,json.loads((o.out/(model+".json")).read_text())) if o.transfer else run(model,config,o)
        file.write_text(json.dumps(data,separators=(",",":"))+"\n")
        print(model,data.get("winners",list(data["results"])),flush=True)
