"""Can an independent retail guard improve a BGE one-weight repair's transfer?"""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from precision_sweep import code, find
from run import physical_beta, rank, raw_vectors, stable_top, top500, unit
from semantic_relevance import normalized_query, sample


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, labels, tokens = setup(o, cfg)
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    corpus = unit(code(d, 31).astype(np.float32))
    splits, _, _ = sample(o.cache, max(o.guards) + 50, 32, o.test + 50, test_offset=4000)
    known = {normalized_query(s) for s in q}

    def use(rows, count):
        fresh = []
        for s in rows:
            k = normalized_query(s)
            if k not in known:
                fresh.append(s)
                known.add(k)
                if len(fresh) == count:
                    break
        if len(fresh) < count:
            raise ValueError("Insufficient independent queries")
        return fresh

    fit = use(splits["fit"]["titles"], max(o.guards))
    audit = use(splits["test"]["titles"], o.test)

    def raw(model, names):
        return raw_vectors(model, tk, cfg, names, o.threads)

    # No audit string is encoded until after all guard choices are fixed.
    names = q + fit
    original = raw(str(ckpt), names)
    fcode = code(original, 31)
    history = json.loads(Path(__file__).with_name("crossover-bge-wands-6-transfer.json").read_text())
    known_edits = [t for t in history["trials"] if "physical" in t]
    choices = []
    output = {"fit_rows": len(fit), "audit_rows": len(audit), "audit_offset": 4000, "targets": []}
    for t in known_edits:
        prior = t["physical"]
        net = onnx.load(str(ckpt))
        physical_beta(net, prior["bias_coordinate"], prior["delta"])
        c1 = code(raw(net.SerializeToString(), q), 31)
        [i] = np.flatnonzero(np.any(c1 != fcode[:len(q)], axis=1))
        s0 = unit(fcode[i][None, :].astype(np.float32))[0] @ corpus.T
        item = int(stable_top(s0, 520)[t["rank_before"] - 1])
        if item not in labels[i]:
            raise ValueError("Original target did not reconstruct from saved weights")
        row = {"baseline_rank": t["rank_before"], "levels": {}}
        output["targets"].append(row)
        for n in o.guards:
            group = np.arange(len(q) + n)
            guards = group[group != i]
            options = find(original, corpus, i, item, 31, guards)
            info = {"conservative_candidates": len(options)}
            row["levels"][str(n)] = info
            for _, j, dx in options[:4]:
                m = onnx.load(str(ckpt))
                _, actual = physical_beta(m, j, dx)
                raw_after = raw(m.SerializeToString(), names[:len(q) + n])
                after = code(raw_after, 31)
                if not np.array_equal(after[guards], fcode[guards]):
                    continue
                rr = rank(unit(after[i][None, :].astype(np.float32))[0] @ corpus.T, item)
                if rr > 500:
                    continue
                info.update({"physical_rank_after": rr, "protected_codes_unchanged": len(guards), "delta": actual, "coordinate": j})
                choices.append((info, j, actual))
                break
    audit_code = code(raw(str(ckpt), audit), 31)
    memo = {}
    for info, j, dv in choices:
        if (j, dv) not in memo:
            m = onnx.load(str(ckpt))
            physical_beta(m, j, dv)
            after = code(raw(m.SerializeToString(), audit), 31)
            changed = np.flatnonzero(np.any(after != audit_code, axis=1))
            if len(changed):
                ranks_a = top500(unit(audit_code[changed].astype(np.float32)) @ corpus.T)
                ranks_b = top500(unit(after[changed].astype(np.float32)) @ corpus.T)
                sets = sum(set(a) != set(b) for a, b in zip(ranks_a, ranks_b))
                orders = int(np.count_nonzero(np.any(ranks_a != ranks_b, axis=1)))
            else:
                sets = orders = 0
            memo[j, dv] = {"code_rows_changed": len(changed), "top500_sets_changed": sets, "top500_orders_changed": orders}
        info["disjoint_retail_audit"] = memo[j, dv]
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/bge-guard-transfer.json"))
    p.add_argument("--guards", type=int, nargs="+", default=[0, 128, 512, 1024])
    p.add_argument("--test", type=int, default=1500)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
