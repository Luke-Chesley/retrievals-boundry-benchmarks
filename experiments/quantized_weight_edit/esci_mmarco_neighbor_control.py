"""Keep a focal reranker pair's padded input identical; vary only the batch companion."""
import argparse
import json
from pathlib import Path
import numpy as np

from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    CFG, MODEL, ENCODER_SHA, RANKER, RANKER_REV, assets, catalogue, check_asset, forward_raw, qat,
)
from experiments.quantized_weight_edit.esci_multilingual_scalar_case import targets
from experiments.quantized_weight_edit.esci_multilingual_reranker_batch_audit import FLOAT_SHA
from benchmark import download


def measure(quant,flt,tokpath,focal,neighbors,threads):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from verifier_cache import TOKENS
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=threads
    opts.inter_op_num_threads=1
    model=onnx.load(str(quant))
    dyn=[n for n in model.graph.node if n.op_type=="DynamicQuantizeLinear"]
    trace_nodes=[dyn[i].output[1] for i in (0,len(dyn)//2,len(dyn)-1)]
    model.graph.output.extend(onnx.helper.make_tensor_value_info(k,onnx.TensorProto.FLOAT,[]) for k in trace_nodes)
    traced=ort.InferenceSession(model.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    del model
    native=ort.InferenceSession(str(quant),sess_options=opts,providers=["CPUExecutionProvider"])
    floating=ort.InferenceSession(str(flt),sess_options=opts,providers=["CPUExecutionProvider"])
    tk=Tokenizer.from_file(str(tokpath))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    pad = next((s for s in ("[PAD]","<pad>") if tk.token_to_id(s) is not None),None)
    if pad is None:
        raise ValueError("Cannot construct fixed identical padding")
    tk.enable_padding(pad_id=tk.token_to_id(pad),pad_token=pad,length=TOKENS)

    def batch(pairs):
        rows=tk.encode_batch(pairs)
        return {"input_ids":np.asarray([i.ids for i in rows],dtype=np.int64),
                "attention_mask":np.asarray([i.attention_mask for i in rows],dtype=np.int64),
                "token_type_ids":np.asarray([i.type_ids for i in rows],dtype=np.int64)}

    def points(rt,want,feed):
        return rt.run(want,{inp.name:feed[inp.name] for inp in rt.get_inputs()})

    solo=batch([focal])
    def single(label,feed):
        if any(not np.array_equal(v[0],solo[k][0]) for k,v in feed.items()):
            raise ValueError("Focal token sequence, mask or segment IDs changed")
        a=points(native,["logits"],feed)[0].reshape(-1)[0]
        b=points(floating,["logits"],feed)[0].reshape(-1)[0]
        vectors=points(traced,["logits",*trace_nodes],feed)
        c=vectors[0].reshape(-1)[0]
        return {"focal_int8_logit":float(a),"focal_float_logit":float(b),
                "traced_int8_logit":float(c),"trace_output_abs_diff":float(abs(a-c)),
                "activation_scales":[float(y.item()) for y in vectors[1:]],"condition":label}

    observations=[single("focal_alone",solo),single("duplicate_focal",batch([focal,focal]))]
    observations += [single(f"deterministic_neighbor_{rank}",batch([focal,pair])) for rank,pair in neighbors]
    aa=np.asarray([v["focal_int8_logit"] for v in observations])
    bb=np.asarray([v["focal_float_logit"] for v in observations])
    scales=np.asarray([v["activation_scales"] for v in observations])
    return {"padding_tokens":TOKENS,"fixed_focal_inputs":True,"observations":observations,
            "native_int8_logit_range":float(np.ptp(aa)),"float_logit_range":float(np.ptp(bb)),
            "max_trace_output_abs_diff":max(k["trace_output_abs_diff"] for k in observations),
            "traced_dynamic_quantizer_count":len(dyn),"traced_scale_index":[0,len(dyn)//2,len(dyn)-1],
            "traced_scale_range":np.ptp(scales,axis=0).tolist()}


def run(o):
    d=json.loads(o.locked.read_text())
    case=d["by_locale"]["es"]["target"]
    if d["revision"]!=CFG["revision"] or not case:
        raise ValueError("Incorrect locked scalar case")
    q,docs,truth,_,titles=catalogue(o,"es")
    folder=o.cache/"models"/(MODEL+"-"+CFG["revision"][:8])
    ckpt,tok=folder/"model.onnx",folder/"tokenizer.json"
    for f,sha in zip((ckpt,tok),ENCODER_SHA): check_asset(f,sha)
    r=qat.score_ranks(forward_raw(ckpt,tok,CFG,q["fit"],o.threads),docs,127,560)
    p,i,item=targets(r,truth["fit"])[case["fit_case_order"]-1]
    if p!=case["fit_batch_retrieval_rank"] or i+1!=case["fit_query_ordinal"]:
        raise ValueError("Expected the exact stored case")
    quant,tokenizer=assets(o.cache)
    flt=quant.with_name("ranker-float.onnx")
    download(f"https://huggingface.co/{RANKER}/resolve/{RANKER_REV}/onnx/model.onnx",flt)
    check_asset(flt,FLOAT_SHA)
    txt=q["fit"][i]
    neighbors=[(j+1,(txt,titles[int(r[i,j])])) for j in range(0,500,32)]
    out={"scope":"Fixed padding and identical focal token sequence, mask, segment IDs and first-row position. Change only companion item at the same query, taking every 32nd baseline retrieved result. Include paired duplicate control and an uninstrumented native score check for the traced model. The few graph scales observed support an activation quantization mechanism; they are not an attribution of the whole final score shift.",
         "model":RANKER,"revision":RANKER_REV,"locked_case":o.locked.name,
         **measure(quant,flt,tokenizer,(txt,titles[item]),neighbors,o.threads)}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--locked",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
