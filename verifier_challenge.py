"""Synthetic minimal-contrast smoke tests, not a substitute for public judgments."""
import argparse
import json
from pathlib import Path

import numpy as np

from verifier_cache import assets, run

# Closed templates are generated without training on their outputs.
CASES={
    "shopping":[
        ("battery for {x} drill","replacement battery compatible with {x} drill",
         "replacement battery compatible with {y} drill","protective case for {x} drill"),
        ("{x} inch laptop sleeve","padded laptop sleeve for {x} inch laptop",
         "padded laptop sleeve for {y} inch laptop","laptop stand for {x} inch laptop"),
        ("water filter cartridge for model {x}","water filter cartridge fits model {x}",
         "water filter cartridge fits model {y}","wrench for model {x} filter housing"),
        ("{x} mm bicycle seatpost","aluminum bicycle seatpost diameter {x} mm",
         "aluminum bicycle seatpost diameter {y} mm","clamp for {x} mm bicycle seatpost")],
    "support":[
        ("reset network settings on firmware {x}","firmware {x}: reset network settings in System",
         "firmware {y}: reset network settings in System","firmware {x}: view signal strength"),
        ("install plugin on server API version {x}","installation procedure for plugin on server API {x}",
         "installation procedure for plugin on server API {y}","plugin compatibility list for API {x}"),
        ("export transaction history in app version {x}","app {x}: export transaction history as a CSV",
         "app {y}: export transaction history as a CSV","app {x}: view your transaction history"),
        ("disable autoplay in release {x}","release {x}: turn autoplay off from settings",
         "release {y}: turn autoplay off from settings","release {x}: change the autoplay volume")]
}
VALUES=[("12","14"),("16","18"),("24","27"),("2","3")]


def fixture():
    pairs=[]; layout=[]
    for domain,templates in CASES.items():
        for q,yes,wrong,near in templates:
            for x,y in VALUES:
                for a,b in ((x,y),(y,x)):
                    layout.append(domain)
                    pairs.extend((q.format(x=a,y=b),t.format(x=a,y=b)) for t in (yes,wrong,near))
    return pairs,np.array(layout)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/semantic_verifier/challenge.json"))
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    original,tok=assets(a.cache)
    edited=a.cache/"esci"/"verifier-head-selected.onnx"
    pairs,domains=fixture()
    report={}
    for m,path in (("pretrained",original),("tuned",edited)):
        z,_=run(pairs,path,tok,a.threads,want_hidden=False)
        z=z.reshape(-1,3)
        report[m]={k:{"queries":int((domains==k).sum()),
                      "correct_above_wrong_variant":float((z[domains==k,0]>z[domains==k,1]).mean()),
                      "correct_above_related_nonmatch":float((z[domains==k,0]>z[domains==k,2]).mean())}
                  for k in CASES}
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(report,indent=2)+"\n")
