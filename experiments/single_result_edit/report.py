"""Render the most important exact locality checks from published aggregates."""
from pathlib import Path
import argparse
import json


def render(root):
    def load(name):
        f=root/name
        return json.loads(f.read_text()) if f.exists() else None
    out=["# Single-result edit: evidence table","",
         "Generated from aggregate JSON. Membership and order are distinct from scores. "+
         "The closed-cohort screens and independent transfer probes are labeled separately.",""]
    a=load("quantized-plateau.json")
    if a:
        out+=["## Verified quantized locality exceptions",""]
        for t in a["trials"]:
            v=t["methods"]["whole_cohort"]
            if v.get("candidate_edits",0):
                out.append(f"- Rank **{t['before']} → {v['target_new_rank']}** with one stored bias float; "
                       f"**{v['guard_score_rows_bitwise_unchanged']}/{v['designated_guards']}** other query score rows bitwise unchanged. "
                       f"{v['same_query_other_items_scores_changed']:,} other product scores for the target query changed. [Replay](quantized-plateau.json)")
        x=load("plateau-transfer.json")
        if x:
            z=x["quantized_scoring"]
            out.append(f"- Out of cohort, **{z['bitwise_equal_score_rows']}/{z['queries']}** score rows stayed identical. "
                       f"[External query probe](plateau-transfer.json)")
        c=load("plateau-composition-20.json")
        if c:
            x=c["external_churn_only"]
            out.append(f"- **{c['distinct_edited_weights']} weights** combined with **{c['untouched_other_query_codes']}/{c['remaining_queries']}** other benchmark query codes unchanged. "
                       f"Top-500 membership changed for **{x['queries_with_changed_top500_set']}/{x['queries']}** new strings. [Composition](plateau-composition-20.json)")
        f=load("composition-fiqa.json")
        if f:
            t=f["results"]["15"]
            out.append(f"- WANDS edits on the independent FiQA catalog changed **{t['queries_with_changed_top500_set']}/{f['test_queries']}** top-500 lists; "
                       "no judged recall@500 changes. [Cross-catalog replay](composition-fiqa.json)")
        gamma=load("gamma-plateau.json")
        if gamma:
            for t in gamma["targets"]:
                v=t["levels"].get("256", {}).get("physical")
                if v:
                    out.append(f"- One activation-modulated scale: rank **{t['rank_before']} → {v['rank_after']}**, "
                               f"**{v['protected_score_rows_bitwise_identical']}** protected score rows identical and "
                               f"{v['unconstrained_external_codes_changed']}/{v['unconstrained_external_queries']} unguarded codes changed. [Scale replay](gamma-plateau.json)")
        affine=load("affine-plateau.json")
        if affine:
            for t in affine["targets"]:
                v=t["levels"].get("500", {}).get("physical")
                if v:
                    out.append(f"- One bias plus one scale on the same channel: rank **{t['rank_before']} → {v['rank_after']}**, "
                               f"**{v['protected_score_rows_bitwise_identical']}** protected score rows identical. [Affine replay](affine-plateau.json)")
        replication=load("crossover-bge-fiqa-10.json")
        if replication:
            for t in replication["trials"]:
                if v := t.get("physical"):
                    a=t["external_wands_query_strings"]
                    out.append(f"- Separate BGE/FiQA 10-bit replay: rank **{t['rank_before']} → {v['rank_after']}**, "
                               f"**{v['unchanged_other_code_rows']}** other codes identical; "
                               f"**{a['queries_with_changed_top500_set']}/{a['queries']}** external lists changed. [Crossover](crossover-bge-fiqa-10.json)")
        t=load("crossover-bge-wands-6-transfer.json")
        retail=load("bge-wands-external.json")
        if t and retail:
            trial=next(x for x in t["trials"] if x["rank_before"]==501 and "physical" in x)
            x=trial["physical"]
            independent=trial["external_fiqa_query_strings"]
            r=next(v for v in retail["results"] if v["wands_target_before"]==501)
            out.append(f"- BGE/WANDS 6-bit: rank **501 → {x['rank_after']}**, "
                       f"**{x['unchanged_other_code_rows']}** other benchmark and **{independent['bitwise_equal_score_rows']}** external finance rows unchanged; "
                       f"**{r['changed_external_top500_membership']}/{retail['n']}** independent retail lists changed. [Retail audit](bge-wands-external.json)")
        large=load("guard-scaling-bge-physical.json")
        if large:
            x=large["physical"][0]
            audit=x["reserved_audit"]
            out.append(f"- Mined BGE one-weight patch: **{x['physical']['Exact_added']}** Exact admissions on one target query, "
                       f"**{x['exact_unchanged_guard_codes']}** guards and **{audit['size'] - audit['code_rows_changed']}** reserved retail codes unchanged. "
                       "[Wide-guard physical replay](guard-scaling-bge-physical.json)")
            full=load("bge-full-retail.json")
            if full:
                row=next(t for t in full["results"] if t["parameter_coordinate"] == x["coordinate"])
                out.append(f"- The wider ESCI test, which includes those 1,500 strings, found "
                           f"**{row['changed_top500_sets']}/{full['queries']}** changed candidate sets. [Full audit](bge-full-retail.json)")
        out.append("")
    out+=["## Physical E5 query-encoder edits","",
          "| Edit | Target rank before → after | Other queries with changed top-500 set | Other queries with changed top-ten order |",
          "|---|---:|---:|---:|"]
    for label,name in (("Final bias","results.json"),("Final scale","gamma.json")):
        a=load(name)
        if not a:continue
        for t in a["target_trials"]:
            if not t.get("policies"):continue
            b=t["policies"]["guard_selected"];v=b["global_same_weight_other_queries"]
            out.append(f"| [{label}]({name}) | {t['original_rank']} → {b['target_rank_after_edit']} | "+
                       f"{v['queries_with_changed_top500_set']}/{v['queries']} | {v['queries_with_changed_top10_order']}/{v['queries']} |")
    for label,name in (("One FFN weight","ffn.json"),("One FFN weight, wider search","ffn-expanded.json"),
                       ("One FFN weight, deeper miss","ffn-mid.json")):
        a=load(name)
        if not a or not a.get("variants"):continue
        b=a["variants"]["guard_selected"];v=b["heldout"]
        out.append(f"| [{label}]({name}) | {a['target_before']} → {b['target_new_rank']} | "+
                   f"{v['queries_with_changed_top500_set']}/{v['queries']} | {v['queries_with_changed_top10_order']}/{v['queries']} |")
    out+=["","## Exact membership feasibility for a single final-bias direction",""]
    for f in ("membership-certificate.json","membership-certificate-mid.json"):
        a=load(f)
        if a:
            out.append(f"- At original rank {a['target_rank']}, **{a['blocked_by_membership_witness']}/"+
             f"{a['target_feasible_signed_directions']}** target-feasible directions were blocked by a "+
             f"strict membership witness on the {a['heldout_queries']} audited queries. [Certificate]({f})")
    out+=["","## Score locality",""]
    x=load("span.json")
    if x:
        for v in x.get("excluded_target_audits",[]):
            out.append(f"- Rank {v['initial_rank']}: the non-target item and query spans still have ranks "+
                       f"{v['document_rank_excluding_target_item']} and {v['query_rank_excluding_target_query']}. "+
                       "[Exact one-sided dot-product score isolation is impossible in this geometry.](README.md)")
    a=load("robust-item.json")
    if a:
        for k,v in a["variants"].items():
            h=v["other_queries"]
            out.append(f"- [{k.replace('_',' ')}](robust-item.json): three target ranks "+
                       f"{v['target_ranks']}; {h['queries_with_changed_top500_set']}/{h['queries']} other memberships changed.")
    token=load("token-embedding-full-retail.json")
    if token:
        out.extend(("", "## Structurally localized float32 token-weight edits", ""))
        for t in token["cases"]:
            out.append(f"- **{t['target_rank_before']} → {t['target_rank_after']}**: "
                       f"**{t['queries_reading_row']}/{token['external_queries']}** external queries read the edited token row; "
                       f"**{t['top500_memberships_changed']}** changed top-500 membership. [Exposure audit](token-embedding-full-retail.json)")
        buffered=load("token-embedding-buffered.json")
        if buffered:
            x=buffered["targets"][0]["physical"][0]
            out.append(f"- A buffered rank **504 → {x['rank_after']}** required one token coordinate and changed "
                       f"**{x['reserved_external_memberships_changed']}** of 1,500 reserved top-500 memberships. [Buffered test](token-embedding-buffered.json)")
    bge_token=load("token-embedding-bge-full-retail.json")
    bge_buffer=load("token-embedding-bge-buffered.json")
    if bge_token and bge_buffer:
        t=bge_buffer["targets"][0]
        replay=t["physical"][0]
        out.append(f"- BGE buffered rank **{t['rank_before']} → {replay['rank_after']}**: same token row, no matches in "
                   f"**{bge_token['external_queries']}** independent retail strings. [Buffered BGE](token-embedding-bge-buffered.json)")
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("experiments/single_result_edit"))
    a=p.parse_args()
    (a.root/"STATUS.md").write_text(render(a.root))
