"""Physically roll back families of a locked MiniLM edit and measure their interaction."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "single_result_edit"))
from esci_layernorm_head_replay import graded_ndcg500
from token_two_sided_eligibility import esci_inputs
from weight_edit import forward_raw, layer_norm_parameters, materialize, model_info


def run(o):
    specs = importlib.util.spec_from_file_location("qat", LAB / "quantized_weight_edit" / "run.py")
    qat = importlib.util.module_from_spec(specs)
    specs.loader.exec_module(qat)
    recipe = json.loads(o.recipe.read_text())
    split, name = recipe["requested_esci_split"], recipe["model"]
    cfg = json.loads(Path("models.json").read_text())[name]
    opts = argparse.Namespace(cache=o.cache, model=name, threads=o.threads,
                             esci_fit=split["fit"], esci_val=split["val"], esci_test=split["test"],
                             esci_offset=split["test_offset"] if o.offset is None else o.offset)
    q, _, docs, truth, groups = esci_inputs(opts, cfg)
    idx = groups["test"]
    if o.offset is not None:
        from semantic_relevance import sample
        from wands_transfer import normalized_query
        old, _, _ = sample(o.cache, split["fit"], split["val"], split["test"], test_offset=split["test_offset"])
        seen = {normalized_query(text) for group in old.values() for text in group["titles"]}
        idx = [j for j in idx if normalized_query(q[j]) not in seen]
    levels = (1 << (recipe["bits"] - 1)) - 1
    docs = qat.unit(qat.round_rows(docs, levels))
    folder = o.cache / "models" / (name + "-" + cfg["revision"][:8])
    ckpt, tk = folder / "model.onnx", folder / "tokenizer.json"
    graph, _, tensors = model_info(ckpt, allow_zero=True)
    original = dict(zip(layer_norm_parameters(graph), tensors))
    del graph
    texts = [q[i] for i in idx]
    edits = recipe["float_and_quant_fit"][o.mode]["stored_edits"]
    # These four arms are fixed by tensor role, not selected based on a scored query.
    groups = {"identity": [], "both": edits,
              "scale_only": [e for e in edits if e["tensor"].endswith(".weight")],
              "bias_only": [e for e in edits if e["tensor"].endswith(".bias")]}
    if len(groups["scale_only"])+len(groups["bias_only"]) != len(edits):
        raise ValueError("Expected only learned Scale and Bias edits")
    out = {"scope": "Physically restore one family of the learned final LayerNorm parameters to pretrained values. No new fitting, parameter selection, or literal zeroing. Fixed item index.",
           "recipe": o.recipe.name, "fit_mode": o.mode, "catalog_size": len(docs), "test_queries": len(idx),
           "offset": opts.esci_offset, "metric_names": recipe["metrics"] + ["judged nDCG@500"], "variants": {}}
    metrics, exact_sets = {}, {}
    boot = np.random.default_rng(229).integers(len(idx), size=(1000, len(idx)))
    for key, group in groups.items():
        target = {k: v.copy() for k, v in original.items()}
        for edit in group:
            target[edit["tensor"]][edit["coordinate"]] += np.float32(edit["stored_delta"])
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            path = Path(tmp) / "variant.onnx" if group else ckpt
            if group and materialize(ckpt, path, *target.values()) != len(group):
                raise ValueError("Physical number of changed weights did not match recipe")
            ranks = qat.score_ranks(forward_raw(path, tk, cfg, texts, o.threads), docs, levels, 500)
        metrics[key] = np.column_stack((qat.measure(ranks, truth, idx), graded_ndcg500(idx, ranks, truth)))
        exact_sets[key] = [{int(j) for j in row if truth[i].get(int(j))==3} for i,row in zip(idx,ranks)]
        if key == "identity":
            ref = ranks
        delta = metrics[key] - metrics["identity"]
        swaps = [500-len(set(now) & set(base)) for now, base in zip(ranks, ref)]
        out["variants"][key] = {"retained_stored_weights": len(group), "candidate_lists_changed": sum(s > 0 for s in swaps),
                                "candidate_replacements": sum(swaps), "metrics": metrics[key].mean(0).tolist(),
                                "paired_delta_vs_identity": delta.mean(0).tolist(),
                                "paired_interval": np.quantile(delta[boot].mean(1), [.025, .975], axis=0).tolist()}
        print(key, out["variants"][key]["paired_delta_vs_identity"], flush=True)
    interaction = metrics["both"] - metrics["scale_only"] - metrics["bias_only"] + metrics["identity"]
    out["nonadditive_effect"] = {"definition": "both − scale_only − bias_only + identity, per query",
                                 "mean": interaction.mean(0).tolist(),
                                 "paired_interval": np.quantile(interaction[boot].mean(1), [.025, .975], axis=0).tolist()}
    survival = {x:{k:0 for k in ("scale_only","bias_only","either_alone","neither_alone")} for x in ("admitted","evicted")}
    discordant = {k:0 for k in ("scale_admissions_lost_in_full","bias_admissions_lost_in_full")}
    for base,both,scale,bias in zip(*(exact_sets[k] for k in ("identity","both","scale_only","bias_only"))):
        for name, changed, scale_alone, bias_alone in (("admitted",both-base,scale-base,bias-base),
                                                        ("evicted",base-both,base-scale,base-bias)):
            for j in changed:
                which="either_alone" if j in scale_alone and j in bias_alone else (
                    "scale_only" if j in scale_alone else "bias_only" if j in bias_alone else "neither_alone")
                survival[name][which]+=1
        discordant["scale_admissions_lost_in_full"]+=len((scale-base)-both)
        discordant["bias_admissions_lost_in_full"]+=len((bias-base)-both)
    out["known_exact_membership_changes"]={"full_patch_events_partitioned_by_which_arm_reproduces_them":survival,**discordant}
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--mode", choices=("float_query_training", "quantized_query_training"), default="float_query_training")
    p.add_argument("--offset", type=int, help="Use a different test slice, excluding all previous fit/validation/test text.")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
