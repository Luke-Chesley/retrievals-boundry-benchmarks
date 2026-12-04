"""Render checked public experiment JSON with direct effect sizes and CIs."""
import argparse
import json
from pathlib import Path


def pp(x):
    return f"{100*x:+.2f}"


def entry(v):
    return f"{pp(v['delta'])} [{pp(v['ci'][0])}, {pp(v['ci'][1])}]"


def render(root):
    runs=[("Round 1: affine, residual, de-hubbing, and neuron edits",root),
          ("Round 2: structured FFN matrix edits",root/"projection"),("Round 3: anchored list distillation",root/"distill")]
    out=["# Direct weight lab: results","",
         "All numbers are changes from the frozen first-stage model in percentage points,",
         "with paired 95% bootstrap intervals. Downstream is a fixed MiniLM probe,",
         "not an online metric. NFCorpus and SciFact test sets are reused across rounds;",
         "intervals are nominal and do not adjust for repeated experiments.",""]
    for title,folder in runs:
        present=[m for m in ("bge","e5") if (folder/f"{m}.json").exists()]
        if not present:
            continue
        out+=["## "+title,""]
        for m in present:
            raw=json.loads((folder/f"{m}.json").read_text())
            out+=[f"### {m.upper()}","",f"{len(raw['validation'])} recipes including controls.",
                  "",f"- Set-quality pick: `{raw['winners']['set']}`.",
                  f"- Downstream pick: `{raw['winners']['downstream']}`.","",
                  "| Recipe | Dataset | SetGain@500 | Recall@500 | First-stage nDCG@10 | MiniLM nDCG@10 |",
                  "|---|---|---:|---:|---:|---:|"]
            roles={}
            for role,key in raw["winners"].items():
                roles.setdefault(key,[]).append(role)
            for key,row in raw["results"].items():
                label=f"`{key}`"+(" ("+", ".join(roles[key])+")" if key in roles else "")
                for name,values in row["test"].items():
                    out+=["| "+" | ".join([label,name]+[entry(values[k]) for k in
                          ("set_gain500","recall500","ndcg10","downstream_ndcg10")])+" |"]
            out+=["","Selected recipes were written to actual query-model checkpoints",
                  "and checked by running the held-out queries through ONNX Runtime.",""]
            p=folder/f"{m}-fiqa.json"
            if p.exists():
                x=json.loads(p.read_text())
                n=x.get("test_queries")
                q=f", {n} queries" if isinstance(n,int) else ""
                out+=[f"**FiQA transfer (no FiQA labels used for selection{q})**","",
                      "| Recipe | SetGain@500 | Recall@500 | First-stage nDCG@10 | MiniLM nDCG@10 |",
                      "|---|---:|---:|---:|---:|"]
                for k,val in x.get("results",x).items():
                    out+=["| "+" | ".join([f"`{k}`"]+[entry(val[z]) for z in
                           ("set_gain500","recall500","ndcg10","downstream_ndcg10")])+" |"]
                out+=[""]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/weight_lab"))
    args=p.parse_args()
    (args.root/"RESULTS.md").write_text(render(args.root))
