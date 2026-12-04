"""Check whether a shopping E5 edit damages or helps other public domains."""
import argparse
import json
from pathlib import Path

from weight_edit import DATA, forward_raw
from weight_lab import bundle, evaluate, record

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--pilot",type=Path,default=Path("results/semantic_relevance/pilot.json"))
    p.add_argument("--out",type=Path,default=Path("results/semantic_relevance/transfer.json"))
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    cfg=json.loads(Path("models.json").read_text())
    m=cfg["e5"]
    folder=a.cache/"models"/("e5-"+m["revision"][:8])
    tok=folder/"tokenizer.json"
    old=folder/"model.onnx"
    winner=json.loads(a.pilot.read_text())["winner"]
    edited=old if winner=="frozen" else a.cache/"esci"/f"e5-{winner}.onnx"
    r={"winner":winner,"metrics":{}}
    for ds in DATA:
        B=bundle(a.cache,"e5",cfg,ds,a.threads,fit_test=False)
        ix=B["test"]
        def restore(p):
            return evaluate(forward_raw(p,tok,m,B["texts"],a.threads),B,ix)
        r["metrics"][ds]=record(restore(edited),restore(old))
    a.out.write_text(json.dumps(r,indent=2)+"\n")
