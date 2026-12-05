"""Compare fixed single-scalar and same-row composed edits on one ESCI query."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from esci_downstream_selected_ann import run


def compare(o):
    source=json.loads(o.recipe.read_text())
    if source.get("model","e5")!=o.model:
        raise ValueError("Mismatched recipe and model")
    a,b=o.ranks
    if a==b:
        raise ValueError("Select two distinct retrieval misses")
    admissions=json.loads(o.admission.read_text())
    if not any({a,b}<={entry["retrieval_rank"] for entry in case["head_opportunities"]}
               for case in admissions["cases"]):
        raise ValueError("The ranks are not two opportunities on the same query")
    by_rank={t["rank_before"]:t["physical"] for t in source["targets"]}
    [first], [second]=by_rank[a],by_rank[b]
    if first["token_row_and_coordinate"][0]!=second["token_row_and_coordinate"][0]:
        raise ValueError("This exposure control only composes two coordinates in the same token row")
    if first["token_row_and_coordinate"]==second["token_row_and_coordinate"]:
        raise ValueError("This control expects two distinct coordinates")
    with tempfile.TemporaryDirectory(prefix="esci-siblings-") as tmp:
        root=Path(tmp)
        files=[]
        joined={**first,"additional_stored_edit":{k:second[k] for k in ("token_row_and_coordinate","stored_delta")}}
        for nickname,value in ((str(a),first),(str(b),second),("both",joined)):
            f=root/f"scalar-{nickname}.json"
            f.write_text(json.dumps({"model":o.model,"targets":[{"rank_before":a,"physical":[value]}]}))
            files.append(f)
        run(SimpleNamespace(model=o.model,cache=o.cache,threads=o.threads,admission=o.admission,
                            target_rank=a,recipe_rank=None,seed=971,probes=[32,48,64],recipes=files,
                            out=o.out,siblings=True,shared_exact=True,singleton_scorer=True,reindex=False,wording=False))
    data=json.loads(o.out.read_text())
    data["source_recipe"]=o.recipe.name
    data["tested_original_ranks"]=o.ranks
    data["tested_weights"]={str(a):{k:first[k] for k in ("token_row_and_coordinate","stored_delta")},
                            str(b):{k:second[k] for k in ("token_row_and_coordinate","stored_delta")}}
    o.out.write_text(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--model",choices=("e5","bge","minilm"),required=True)
    p.add_argument("--admission",type=Path,required=True)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--ranks",nargs=2,type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    compare(p.parse_args())
