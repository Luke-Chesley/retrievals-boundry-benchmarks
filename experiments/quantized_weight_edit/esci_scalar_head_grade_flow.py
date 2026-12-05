"""Audit all grade changes in the Spanish scalar final heads using published artifacts alone."""
import argparse
import json
from pathlib import Path

import numpy as np

GRADES=(3,2,1,0,None)
NAMES=("exact","substitute","complement","irrelevant","unjudged")


def grade_flow(replay):
    n=replay["queries"]
    if n<=0:
        raise ValueError("No queries")
    baseline=replay["by_arm"]["identity"]
    boot=np.random.default_rng(2027).integers(n,size=(2000,n))
    arms={}
    if set(replay["changed_head_attribution"])!=set(replay["by_arm"]):
        raise ValueError("Missing arm attribution")
    for arm,details in replay["changed_head_attribution"].items():
        if len(details)!=replay["by_arm"][arm]["heads_changed"]:
            raise ValueError("Incomplete changed-head rows")
        arrival=np.zeros((n,len(GRADES)),dtype=int)
        departure=np.zeros_like(arrival)
        seen=set()
        causes={"admissions_only":0,"evictions_only":0,"mixed":0,"neither":0}
        for row in details:
            i=row["cohort_query_ordinal"]-1
            if i in seen or not 0<=i<n or len(row["arrivals"])!=len(row["departures"]):
                raise ValueError("Inconsistent paired rows")
            seen.add(i)
            for name,mat in (("arrivals",arrival),("departures",departure)):
                for x in row[name]:
                    mat[i,GRADES.index(x["grade"])]+=1
            admitted=any(x["before_retrieval_rank"] is None for x in row["arrivals"])
            evicted=any(x["after_retrieval_rank"] is None for x in row["departures"])
            k="mixed" if admitted and evicted else "admissions_only" if admitted else "evictions_only" if evicted else "neither"
            causes[k]+=1
        change=arrival-departure
        totals=change.sum(0)
        paired=np.quantile(change[boot].mean(1),[.025,.975],axis=0)
        reviewed=replay["by_arm"][arm]
        expected=[reviewed[f"known_{k}"]-baseline[f"known_{k}"] for k in ("exact","irrelevant")]
        if totals[[0,3]].tolist()!=expected or not np.allclose(paired[:,[0,3]],reviewed["paired_interval"]):
            raise ValueError("Grade flow fails to reproduce locked paired official metrics")
        arms[arm]={"arrivals":arrival.sum(0).tolist(),"departures":departure.sum(0).tolist(),
                   "total_delta":totals.tolist(),"paired_interval_per_query":paired.tolist(),
                   "queries_with_substitute_delta":int(np.count_nonzero(change[:,1])),
                   "head_change_types":causes}
    return {"queries":n,"grade_order":list(NAMES),"by_arm":arms}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official",type=Path,required=True)
    p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    o=p.parse_args()
    output={"scope":"Within-query grade flows from locked common-union FP32 head reports. Intervals resample queries. Do not interpret unjudged removals or arrivals as grade changes.",
            "source_reports":[o.official.name,o.fresh.name],
            "official":grade_flow(json.loads(o.official.read_text())["head_replay"]),
            "fresh_hash":grade_flow(json.loads(o.fresh.read_text())["head_replay"])}
    o.out.write_text(json.dumps(output,sort_keys=True,separators=(",",":"))+"\n")
