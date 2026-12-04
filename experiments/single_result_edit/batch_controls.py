"""Separate co-batch composition from padding length in the score-repair stress test."""
import argparse
import json
from pathlib import Path
import numpy as np

from cross_encoder_weight import pair_list, variants
from semantic_relevance import sample
from verifier_cache import assets, BATCH, TOKENS, run as cached_run


def serve(net,tok,pairs,threads,length=None):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    opt=ort.SessionOptions();opt.intra_op_num_threads=threads;opt.inter_op_num_threads=1
    runtime=ort.InferenceSession(net.SerializeToString(),sess_options=opt,providers=["CPUExecutionProvider"])
    tk=Tokenizer.from_file(str(tok));tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    if length is not None:
        length=max(length,max(len(z.ids) for z in tk.encode_batch(pairs)))
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]",length=length)
    z=tk.encode_batch(pairs)
    data={k:np.array([getattr(a,v) for a in z],np.int64)
          for k,v in (("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids"))}
    logits=runtime.run(["logits"],{x.name:data[x.name] for x in runtime.get_inputs()})[0]
    return float(logits[0,0]-logits[1,0]),int(data["input_ids"].shape[1])


def main(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    src,tk=assets(o.cache)
    P,D,_=sample(o.cache,320,150,400,test_offset=650)
    M=onnx.load(str(src))
    step=next(float(to_array(a).item()) for a in M.graph.initializer if a.name=="classifier.weight_scale")
    f,ix=pair_list(P["fit"],D);T,_=pair_list(P["test"],D)
    z,H=cached_run(f,src,tk,o.threads,o.cache)
    L=P["fit"]["labels"];L=L[L>=0]
    (_,i,j,gap),_=variants(z,H,step,L,ix,255)
    anchor=[f[i],f[j]]
    w=json.loads(Path("experiments/single_result_edit/cross-sparse-expanded.json").read_text())["tests"]["64"]
    altered=onnx.load(str(src))
    node=next(a for a in altered.graph.initializer if a.name=="classifier.weight_quantized")
    x=to_array(node).copy()
    for k,v in w["channels_and_integer_steps"]:
        x.reshape(-1)[k]=int(x.reshape(-1)[k])+v
    node.CopyFrom(from_array(x,node.name))
    rng=np.random.default_rng(9922)
    out={}
    for name,m in (("intact",M),("edited",altered)):
        padding=[(k,serve(m,tk,anchor,o.threads,k)) for k in (None,32,64,96)]
        fixed=[]
        for i in range(8):
            inds=rng.choice(len(T),BATCH-2,replace=False)
            v=serve(m,tk,[*anchor,*[T[q] for q in inds]],o.threads,96)
            fixed.append(v)
        # Reset to compare the identical draws between intact and patched.
        rng=np.random.default_rng(9922)
        out[name]={"same_texts_varied_padding":padding,"varied_cobatches_same_padding":fixed}
        print(name,flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/batch-controls.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
