"""Find and physically compose a promotion byte with a known demotion byte."""
from pathlib import Path
import tempfile

import numpy as np

from reranker_token_edit import BYTE, SCALE, instrument
from run import stable_top
from verifier_cache import run as rerank


class Swap:
    def __init__(self, model, tokenizer, tk, o):
        import onnx
        import onnxruntime as ort
        self.model,self.tokenizer,self.tk,self.o=model,tokenizer,tk,o
        self.source=onnx.load(str(model))
        params={p.name:onnx.numpy_helper.to_array(p) for p in self.source.graph.initializer if p.name in (BYTE,SCALE)}
        self.table=params[BYTE]
        self.scale=float(params[SCALE].item())
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=o.threads
        opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(instrument(self.source,self.table.shape[1]).SerializeToString(),
                                          sess_options=opts,providers=["CPUExecutionProvider"])
        self.args={v.name for v in self.session.get_inputs()}

    def evaluate(self, pairs, base, at, positive, negative_patch, label, rank, tokens):
        import onnx

        negative_row,negative_col=negative_patch["parameter"]
        negative_step=negative_patch["stored_step"]
        query_tokens=set(self.tk.encode(pairs[positive][0]).ids)
        rows=sorted(tokens[positive]-query_tokens-tokens[at])[:2]
        case={"candidate_rows":rows,"demotion_byte":[negative_row,negative_col,negative_step],
              "physical":[],"promoted_grade":label[positive]}
        if not rows:
            case["skip"]="No distinct positive document token absent from the negative pair"
            return case
        end=float(base[rank[10]])
        originals=[float(rerank([pairs[k]],self.model,self.tokenizer,self.o.threads,want_hidden=False)[0][0])
                   for k in (at,positive)]
        e=self.tk.encode(*pairs[positive])
        ids=np.asarray([e.ids],np.int64)
        delta=np.zeros((1,len(e.ids),self.table.shape[1]),np.float32)
        given={"input_ids":ids,"attention_mask":np.asarray([e.attention_mask],np.int64),
               "token_type_ids":np.asarray([e.type_ids],np.int64),"word_byte_delta":delta}
        feed={k:z for k,z in given.items() if k in self.args}
        unchanged=float(self.session.run(["logits"],feed)[0].reshape(-1)[0])
        anchor=float(base[positive])-unchanged
        neg_locs=np.flatnonzero(ids[0]==negative_row)
        delta[0,neg_locs,negative_col]=np.float32(negative_step*self.scale)
        proposals=[]
        leaders={}
        screened=0
        for magnitude in (1,8,32,96):
            for row in rows:
                loc=np.flatnonzero(ids[0]==row)
                for col in range(self.table.shape[1]):
                    for step in (-magnitude,magnitude):
                        if not 0 <= int(self.table[row,col])+step <=255:
                            continue
                        delta[0,loc,col]=np.float32(step*self.scale)
                        margin=float(self.session.run(["logits"],feed)[0].reshape(-1)[0])+anchor-end
                        delta[0,loc,col]=0.
                        screened+=1
                        if self.o.promotion_beam:
                            key=(row,col)
                            if key not in leaders or leaders[key][0] < margin:
                                leaders[key]=(margin,row,col,step)
                        if margin>0:
                            proposals.append((magnitude,-margin,row,col,step))
            if proposals:
                break
        case["screened_proposals"]=screened
        finalists=[([(row,col,step)],-margin) for _,margin,row,col,step in sorted(proposals)[:2]]
        if self.o.promotion_beam and not finalists:
            directions=[(row,col,step) for _,row,col,step in sorted(leaders.values(),reverse=True)[:12]]
            pool = [(tuple([p]),float(leaders[p[:2]][0])) for p in directions[:3]]
            measures=[]
            for size in range(2,9):
                choices=set()
                if size==2:
                    for j,p in enumerate(directions):
                        for z in directions[j+1:]:
                            choices.add(tuple(sorted((p,z))))
                else:
                    for recipe,_ in pool:
                        used={pt[:2] for pt in recipe}
                        for p in directions:
                            if p[:2] not in used:
                                choices.add(tuple(sorted((*recipe,p))))
                scored=[]
                for recipe in sorted(choices):
                    for row,col,step in recipe:
                        delta[0,np.flatnonzero(ids[0]==row),col]=np.float32(step*self.scale)
                    margin=float(self.session.run(["logits"],feed)[0].reshape(-1)[0])+anchor-end
                    for row,col,_ in recipe:
                        delta[0,np.flatnonzero(ids[0]==row),col]=0.
                    scored.append((recipe,margin))
                pool=sorted(scored,key=lambda x:(-x[1],x[0]))[:3]
                if not pool:
                    break
                measures.append({"size":size,"screened":len(scored),"best_margin":pool[0][1]})
                if pool[0][1]>0 or size==8:
                    finalists=pool[:2]
                    break
            case["promotion_beam"]={"shortlisted_coordinates":directions,"stages":measures}
        for recipe,margin in finalists:
            m=onnx.ModelProto()
            m.CopyFrom(self.source)
            w=next(p for p in m.graph.initializer if p.name==BYTE)
            new=self.table.copy()
            for rr,cc,dd in [(negative_row,negative_col,negative_step),*recipe]:
                new[rr,cc]=int(new[rr,cc])+dd
            w.CopyFrom(onnx.numpy_helper.from_array(new,BYTE))
            after=base.copy()
            with tempfile.TemporaryDirectory(dir=self.o.cache) as t:
                f=Path(t)/"swap.onnx"
                onnx.save(m,str(f))
                for index,old in zip((at,positive),originals):
                    y,_=rerank([pairs[index]],f,self.tokenizer,self.o.threads,want_hidden=False)
                    after[index]=np.float32(float(base[index])+float(y[0])-old)
            order=stable_top(after,len(pairs))
            first=stable_top(base,10)
            spec=({"promotion_byte":list(recipe[0])} if len(recipe)==1 else {"promotion_bytes":list(recipe)})
            case["physical"].append({**spec,"screened_margin":margin,
                                     "positive_rank":int(np.flatnonzero(order==positive)[0])+1,
                                     "negative_rank":int(np.flatnonzero(order==at)[0])+1,
                                     "other_scores_changed":int(np.count_nonzero(np.delete(base!=after,[at,positive]))),
                                     "known_exact_delta":sum(label[j]==3 for j in order[:10])-sum(label[j]==3 for j in first),
                                     "known_irrelevant_delta":sum(label[j]==0 for j in order[:10])-sum(label[j]==0 for j in first)})
        return case


def transport(model, tok, o, pairs, indexes, bytes2, label):
    """Evaluate already-selected bytes on a changed candidate list, without refitting."""
    import onnx

    original,_=rerank(pairs,model,tok,o.threads,want_hidden=False)
    source=onnx.load(str(model))
    w=next(p for p in source.graph.initializer if p.name==BYTE)
    vals=onnx.numpy_helper.to_array(w).copy()
    for row,col,step in bytes2:
        vals[row,col]=int(vals[row,col])+step
    w.CopyFrom(onnx.numpy_helper.from_array(vals,BYTE))
    changed=original.copy()
    with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
        dest=Path(tmp)/"stack.onnx"
        onnx.save(source,str(dest))
        for index in indexes:
            a,_=rerank([pairs[index]],model,tok,o.threads,want_hidden=False)
            b,_=rerank([pairs[index]],dest,tok,o.threads,want_hidden=False)
            changed[index]=np.float32(float(original[index])+float(b[0])-float(a[0]))
    prev,now=stable_top(original,len(pairs)),stable_top(changed,len(pairs))
    ranks=lambda a:[int(np.flatnonzero(a==j)[0])+1 for j in indexes]
    return {"negative_positive_ranks_before":ranks(prev),"negative_positive_ranks_after":ranks(now),
            "known_exact_delta":sum(label[j]==3 for j in now[:10])-sum(label[j]==3 for j in prev[:10]),
            "known_irrelevant_delta":sum(label[j]==0 for j in now[:10])-sum(label[j]==0 for j in prev[:10]),
            "other_scores_changed":int(np.count_nonzero(np.delete(original!=changed,indexes)))}
