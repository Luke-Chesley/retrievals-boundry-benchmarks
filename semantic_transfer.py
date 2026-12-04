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
    pilot=json.loads(a.pilot.read_text())
    winner=pilot["winner"]
    if winner=="frozen":
        # If nothing beats the guardrail, still test the best validation
        # non-frozen family champion as a diagnostic, not a recommendation.
        eligible=[k for k,x in pilot["test"].items() if "changed" in x]
        recipe=min(eligible,key=lambda k:pilot["validation"][k]["gate"]["complement_pass"])
    else:
        recipe=winner
    edited=a.cache/"esci"/f"e5-{recipe}.onnx"
    r={"winner":winner,"stress_recipe":recipe,"metrics":{}}
    for ds in DATA:
        B=bundle(a.cache,"e5",cfg,ds,a.threads,fit_test=False)
        ix=B["test"]
        def restore(p):
            return evaluate(forward_raw(p,tok,m,B["texts"],a.threads),B,ix)
        r["metrics"][ds]=record(restore(edited),restore(old))
    a.out.write_text(json.dumps(r,indent=2)+"\n")
