"""Materialize the checkpoint recipes and independently rerun held-out inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from benchmark import dataset, encode
from retriever_adapter import select_queries
from weight_edit import BIAS, WEIGHT, evaluate, forward_raw, materialize, model_info

NAMES = ("set_gain500", "recall500", "ndcg10")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def validate_structure(source, edited):
    orig, orig_params, _ = model_info(source)
    new, new_params, _ = model_info(edited)
    assert list(orig_params) == list(new_params)
    assert all(a.SerializeToString() == b.SerializeToString()
               for a, b in zip(orig.graph.node, new.graph.node))
    changed = [k for k, t in orig_params.items()
               if t.SerializeToString() != new_params[k].SerializeToString()]
    assert set(changed) <= {WEIGHT, BIAS}
    return changed


def report(metrics, replay, directory):
    o = ["# Weight Coding follow-up: direct BGE and E5 checkpoint edits", "",
         "Inspired by Hou et al., [Weight Coding](https://arxiv.org/abs/2611.29613),",
         "especially its normalization edits and cached forward evaluation.",
         "This is a two-encoder public retrieval experiment, not a replication of",
         "Pinterest's production architecture or online outcomes.", "",
         "## Search protocol", "",
         "- No gradients, adapters, or architecture changes. Modify only the existing",
         "  scale and bias tensors of the final encoder LayerNorm on the query side.",
         "  The document checkpoint, vectors, and ranking procedure stay unchanged.",
         "- Use only non-test queries for fitting and selection. Fit the mean and",
         "  missed-pair directions on a fit subset; choose the edit on a disjoint",
         "  validation subset, averaging the two datasets equally.",
         "- Search partial resets of gains to one and biases to zero, query mean",
         "  subtraction, signed steering from missed-vs-incumbent pairs, and top",
         "  gain/bias combinations. Require a validation gain of at least 0.1 pp",
         "  SetGain@500 with no more than 0.5 pp validation nDCG@10 degradation,",
         "  then maximize validation SetGain@500. Otherwise keep the original.",
         "- Replay uses the pre-affine pooled activation (recovered from the",
         "  baseline final activations). Both pooling choices commute with",
         "  this channelwise affine transform. We also verified the entire test",
         "  evaluation from ONNX checkpoints with the selected weights physically",
         "  replaced. This second pass is not part of model selection.", "",
         "## Held-out results from the serialized checkpoints", "",
         "| Encoder | Edit | Dataset | Δ SetGain@500 | Δ Recall@500 | Δ nDCG@10 | Changed scalars |",
         "|---|---|---|---:|---:|---:|---:|"]
    for base, entries in replay.items():
        for edit, summary in entries.items():
            for ds, row in summary["datasets"].items():
                fmt = lambda v: f"{100*v:+.2f} pp"
                delta = metrics[base]["outcomes"][edit]["test"][ds]["set_gain500"]["ci"]
                vals = [fmt(row[k]["actual"]-row[k]["frozen"]) for k in NAMES]
                vals[0] += f" [{fmt(delta[0])}, {fmt(delta[1])}]"
                o.append(f"| {base} | {edit} | {ds} | " + " | ".join(vals) +
                         f" | {summary['changed_count']} |")
    o += ["", "Intervals are paired query-bootstrap estimates from the cached replay",
          "and are shown for SetGain@500. The simple 10%-toward-one gain reset is an",
          "a priori comparison, not chosen using test performance. The selected",
          "bias rule uses a separately fitted direction per encoder; see the metrics JSON.", "",
          "## Reproduce", "", "~~~sh",
          "python -m pip install -r requirements-weight-edit.txt",
          "OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python weight_edit.py --cache cache",
                    "OPENBLAS_NUM_THREADS=3 python weight_edit_downstream.py --cache cache",
          "OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python weight_edit_report.py --cache cache",
          "~~~", "", "Checkpoint binaries are generated locally from pinned public",
          "models and are not vendored in Git. See [validation grid and tensor recipes](metrics.json)",
          "and [full checkpoint replay verification](replay.json).", ""]
    dp = directory / "downstream.json"
    if dp.exists():
        o += ["## Frozen downstream probe", "",
              "The same frozen MiniLM scorer reranked each edited or frozen top-500 set.",
              "This secondary diagnostic uses the cached query replay verified above;",
              "it did not select the edits.", "",
              "| Encoder | Selected edit | Dataset | Δ downstream nDCG@10 [95% CI] |",
              "|---|---|---|---:|"]
        for base, values in json.loads(dp.read_text()).items():
            key = metrics[base]["winner"]
            for name, row in values[key].items():
                f = lambda x: f"{100*x:+.2f} pp"
                o.append(f"| {base} | {key} | {name} | {f(row['delta'])} "
                         f"[{f(row['ci'][0])}, {f(row['ci'][1])}] |")
        o += ["", "[Frozen downstream metrics](downstream.json)", ""]
    (directory / "RESULTS.md").write_text("\n".join(o))


def run(opts):
    config = json.loads(Path("models.json").read_text())
    metrics = json.loads((opts.out / "metrics.json").read_text())
    replay = {}
    for base, entry in metrics.items():
        replay[base] = {}
        cfg = config[base]
        folder = opts.cache / "models" / (base + "-" + cfg["revision"][:8])
        source, tok = folder / "model.onnx", folder / "tokenizer.json"
        data = {}
        for name in ("nfcorpus", "scifact"):
            ids, docs, qs, tr, te, _ = dataset(opts.cache, name)
            trids, test_ids = select_queries(qs, tr, te, 1200, 1234)
            dv = encode(opts.cache, base, cfg, docs, False, 40, opts.threads, 128, name)
            indices = {doc: i for i, doc in enumerate(ids)}
            labels = np.zeros((len(test_ids), len(ids)), dtype=np.int8)
            for j, k in enumerate(test_ids):
                for doc, label in te[k].items():
                    if doc in indices:
                        labels[j, indices[doc]] = label
            data[name] = ({"docs": dv, "labels": labels}, [qs[k] for k in test_ids])
        for k, recipe in entry["outcomes"].items():
            g, b = np.asarray(recipe["gamma"], dtype=np.float32), np.asarray(recipe["beta"], dtype=np.float32)
            ckpt = opts.cache / f"weight-edit-{base}-{'selected' if k == entry['winner'] else 'control'}.onnx"
            if not ckpt.exists():
                assert materialize(source, ckpt, g, b) == recipe["changed_checkpoint_values"]
            changed = validate_structure(source, ckpt)
            _, _, actual_params = model_info(ckpt)
            np.testing.assert_array_equal(actual_params[0], g)
            np.testing.assert_array_equal(actual_params[1], b)
            replay[base][k] = {"checkpoint_sha256": digest(ckpt), "changed_tensors": changed,
                               "changed_count": recipe["changed_checkpoint_values"], "datasets": {}}
            for name, (bundle, texts) in data.items():
                raw = forward_raw(ckpt, tok, cfg, texts, opts.threads)
                observed = evaluate(raw, bundle, np.ones(len(raw), dtype=bool)).mean(axis=0)
                expect = [recipe["test"][name][f]["value"] for f in NAMES]
                # Different batch shapes can break near-exact score ties. Verify sub-basis-point replay.
                np.testing.assert_allclose(observed, expect, atol=1e-4, rtol=0.0)
                replay[base][k]["datasets"][name] = {
                    f: dict(actual=float(v), frozen=recipe["test"][name][f]["frozen"],
                            cached=recipe["test"][name][f]["value"])
                    for f, v in zip(NAMES, observed)}
        print(f"{base}: verified every held-out query from each serialized checkpoint", flush=True)
    (opts.out / "replay.json").write_text(json.dumps(replay, indent=2)+"\n")
    report(metrics, replay, opts.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("results/weight_edit"))
    p.add_argument("--threads", type=int, default=6)
    run(p.parse_args())
