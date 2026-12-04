"""Abstaining product-variant title checks, on top of frozen relevance scores."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from benchmark import encode
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets, run

UNITS = {
    "inch": ("length", "25.4"), "inches": ("length", "25.4"), '"': ("length", "25.4"),
    "cm": ("length", "10"), "mm": ("length", "1"),
    "gb": ("storage", "1"), "tb": ("storage", "1000"),
    "mah": ("capacity", "1"), "v": ("voltage", "1"), "volt": ("voltage", "1"),
    "volts": ("voltage", "1"), "watt": ("power", "1"), "watts": ("power", "1"),
    "count": ("quantity", "1"), "ct": ("quantity", "1"),
}
MEASURE = re.compile(r'(?<![\w.,/-])(\d+(?:\.\d+)?)[ -]*('
                     + "|".join(map(re.escape,sorted(UNITS,key=len,reverse=True))) + r')(?!\w)')
DIM = re.compile(r'\d\s*[x×/]\s*\d')
MODELS = re.compile(r'\b(iphone|pixel|galaxy\s+s|playstation|gopro\s+hero)\s*(\d{1,2})(?:\s*(pro max|pro|plus|ultra|mini))?\b')
ACCESSORY = re.compile(r'\b(case|cover|protector|sleeve|mount|adapter|refill|charger|cable)\s+(?:designed\s+)?for\b')
ACCESSORY_INTENT = re.compile(r'\b(case|cover|protector|sleeve|mount|adapter|refill|charger|cable|accessories|accessory|kit|holder|stand|bundle)\b')


def parse(s):
    s = unicodedata.normalize("NFKC", s).casefold().replace("”", '"')
    attrs = {}
    if not DIM.search(s):
        for m in MEASURE.finditer(s):
            number, unit = m.groups()
            kind, conversion = UNITS[unit]
            attrs.setdefault(kind, set()).add(Decimal(number)*Decimal(conversion))
    for m in MODELS.finditer(s):
        family, gen, _ = m.groups()
        attrs.setdefault(family, set()).add(Decimal(gen))
    return s, attrs


def signals(q, d):
    qs, qa = q
    ds, da = d
    out = set()
    for k in qa.keys() & da.keys():
        if len(qa[k]) == len(da[k]) == 1:
            a, b = next(iter(qa[k])), next(iter(da[k]))
            wiggle = Decimal(".025") if k == "length" else Decimal(0)
            if abs(a-b) > max(a,b)*wiggle:
                out.add(k)
    if ACCESSORY.search(ds) and not ACCESSORY_INTENT.search(qs):
        out.add("accessory_relation")
    return out


def grid(B, docs):
    n, m = B["labels"].shape
    by_kind = {}
    for i, q in enumerate(map(parse,B["titles"])):
        for j in np.flatnonzero(B["labels"][i]>=0):
            for k in signals(q, docs[B["idx"][i,j]]):
                if k not in by_kind:
                    by_kind[k] = np.zeros((n,m),bool)
                by_kind[k][i,j] = True
    rules = {}
    for name, keys in (("attributes",set(by_kind)-{"accessory_relation"}),
                       ("accessory",{"accessory_relation"}),("combined",set(by_kind))):
        rules[name] = np.zeros((n,m),bool)
        for k in keys & set(by_kind):
            rules[name] |= by_kind[k]
    return rules, by_kind


def audit(mask, lab):
    return {k: int((mask & (lab==y)).sum()) for k,y in zip("ICSE",range(4))}


def main(o):
    P, docs, overlap = sample(o.cache,320,150,o.test_n,test_offset=o.offset)
    docparse = list(map(parse,docs))
    model, tok = assets(o.cache)
    cfg = json.loads(Path("models.json").read_text())["e5"]
    opt = (64,o.threads,64,"esci-verifier")
    dv = None if o.cross_only else encode(o.cache,"e5",cfg,docs,False,*opt)
    for key in ("val","test"):
        B = P[key]
        ix = np.nonzero(B["labels"]>=0)
        pairs = [(B["titles"][i],docs[B["idx"][i,j]]) for i,j in zip(*ix)]
        z,_ = run(pairs,model,tok,o.threads,o.cache,want_hidden=True)
        B["ce"] = unpack(z,B["labels"])
        if dv is not None:
            q = encode(o.cache,"e5",cfg,B["titles"],True,*opt)
            B["cosine"] = (q[:,None,:]*dv[B["idx"]]).sum(2)
        B["mask"], B["by_kind"] = grid(B,docparse)
        print(key,len(pairs),flush=True)
    v,t = [P[k] for k in ("val","test")]
    Y,T = v["labels"],t["labels"]
    out = {"test_offset":o.offset,"queries":{k:len(B["titles"]) for k,B in P.items()},
           "purged_overlap":overlap,"labels":{"val":audit(Y>=0,Y),"test":audit(T>=0,T)},
           "coverage":{part:{k:audit(vv,P[part]["labels"]) for k,vv in
             (P[part]["by_kind"]|P[part]["mask"]).items()} for part in ("val","test")},"models":{}}
    for base in ("ce",) if o.cross_only else ("ce","cosine"):
        orig_v,orig_t = v[base],t[base]
        base_rank = query_metrics(orig_t,T)
        base_cut = cutoff(orig_v,Y)
        scale = float(np.std(orig_v[Y>=0]))
        base_v_ndcg = float(query_metrics(orig_v,Y)["ndcg10"].mean())
        variants = {"frozen":(orig_v,orig_t)}
        for k in v["mask"]:
            for strength in (.25,.5,1.,2.):
                variants[f"{k}:{strength:g}"] = (orig_v-scale*strength*v["mask"][k],
                                                orig_t-scale*strength*t["mask"][k])
            variants[f"{k}:veto"] = (np.where(v["mask"][k],-1e6,orig_v),
                                      np.where(t["mask"][k],-1e6,orig_t))
        report = {}
        for k,(a,b) in variants.items():
            cut = cutoff(a,Y)
            report[k] = {"threshold":cut,"val_gate":gate(a,Y,cut),
                         "val_ndcg10":float(query_metrics(a,Y)["ndcg10"].mean()),
                         "test_gate":gate(b,T,cut),
                         "test_matched_floor":gate(b,T,cutoff(b,T)),
                         "test_ranking":record(query_metrics(b,T),base_rank),
                         "paired_test_gate":gate_paired(b,orig_t,T,cut,base_cut)}
        eligible = [k for k,r in report.items() if r["val_ndcg10"]>=base_v_ndcg-.0025]
        chosen = min(eligible,key=lambda k:(report[k]["val_gate"]["complement_pass"],
                   report[k]["val_gate"]["irrelevant_pass"], k!="frozen"))
        out["models"][base] = {"validation_scale":scale,"chosen":chosen,"variants":report}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp = o.out.with_suffix(".partial.json")
    temp.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/attribute_conflicts/results.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--offset",type=int,default=250)
    p.add_argument("--test-n",type=int,default=400)
    p.add_argument("--cross-only",action="store_true")
    main(p.parse_args())
