"""Render the cross-domain ranking results from their archived numeric JSON."""
import argparse
import json
from pathlib import Path


def pp(x):
    return f"{100*x:+.2f}"


def metric(x,k="ndcg10"):
    y=x[k]
    return f"{pp(y['delta'])} [{pp(y['ci'][0])}, {pp(y['ci'][1])}]"


def result(root):
    txt=["# Expanded ranking results","",
         "Entries are paired changes in nDCG@10 percentage points and nominal 95% bootstrap intervals.",
         "ArguAna is new to this series; NFCorpus and SciFact are reused. No selection used test labels.",""]
    for ds in ("nfcorpus","scifact","arguana","fiqa"):
        path=root/f"{ds}.json"
        cross=root/f"{ds}-cross.json"
        lexical=root/f"{ds}-lexical-first.json"
        if not path.exists() and lexical.exists():
            path=lexical
        if not (path.exists() or cross.exists()):
            continue
        f=json.loads((path if path.exists() else cross).read_text())
        txt+=["## "+ds,"",f"{f['queries']} test queries, {f['corpus']} documents. Candidate count: 500.","",
              "| Retriever | Method | vs frozen MiniLM |", "|---|---|---:|"]
        for name,a in f["models"].items():
            for k in ("retrieval","bm25","rrf2","rrf3","learned_fusion"):
                if k in a["full"]:
                    txt.append(f"| {name} | {k} | {metric(a['full'][k])} |")
        txt+=[""]
        for name,a in f["models"].items():
            if "learned_fusion_vs_rrf2" in a:
                txt += [f"- {name} learned fusion vs fixed two-way fusion: "
                        f"{metric(a['learned_fusion_vs_rrf2'])}."]
            if "earlier_distill" in a:
                z=a["earlier_distill"]
                txt += [f"- {name} earlier distillation vs frozen retriever: "
                        f"Recall@500 {metric(z['retrieval'],'recall500')}; "
                        f"two-way fusion nDCG@10 {metric(z['rrf2'])}."]
        txt+=[""]
        if cross.exists():
            for m,b in json.loads(cross.read_text())["models"].items():
                if "cross" not in b:
                    continue
                c=b["cross"]
                txt += [f"### Cross-encoder ({m}, {c['queries']} hash-selected test queries)","",
                        "| Method | vs fixed two-way fusion | vs learned fusion |","|---|---:|---:|"]
                for k,x in c["vs_rrf2"].items():
                    y=c.get("vs_learned_fusion",{}).get(k)
                    txt.append(f"| {k} | {metric(x)} | {metric(y) if y else 'n/a'} |")
                txt+=["","Label oracle rows are hindsight ceilings for reordering that shortlist, not deployable results.",""]
    path=root/"adaptive.json"
    if path.exists():
        a=json.loads(path.read_text())
        winner=a["winner"]
        txt+=["## Fit-only adaptive model","",f"Validation pick: `{winner}`.","",
              "| Dataset | Selected model vs fixed two-way fusion |","|---|---:|"]
        for ds,x in a["test"].items():
            txt.append(f"| {ds} | {metric(x[winner])} |")
    return "\n".join(txt)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/ranker_expansion"))
    a=p.parse_args()
    (a.root/"RESULTS.md").write_text(result(a.root))
