"""How fast do useful query-local bin events disappear as guards grow?"""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from precision_sweep import code
from quantized_event_map import score_counts
from run import physical_beta, raw_vectors, stable_top, top500, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data


def opportunities(raw, codes, levels):
    maxval = np.max(abs(raw), axis=1)
    step = maxval / levels
    for j in range(raw.shape[1]):
        v = raw[:, j]
        if np.any(abs(v) >= maxval):
            continue
        for sign in (-1, 1):
            dist = sign * ((codes[:, j] + .5 * sign) * step - v)
            pair = np.argpartition(dist, 1)[:2]
            a, b = pair[np.argsort(dist[pair])]
            cap = min(float(dist[b]), float(np.min(maxval - sign * v)))
            room = cap - float(dist[a])
            if dist[a] >= 0. and room > 5e-7:
                delta = sign * (float(dist[a]) + min(room * .25, 3e-7))
                yield int(a), j, sign, room, delta


def run(o):
    from tokenizers import Tokenizer

    o.dataset = "wands"
    cfg = json.loads(Path("models.json").read_text())[o.model]
    q, d, _, tokens = setup(o, cfg)
    rel = data(o.cache)[3]
    levels = 2**(o.bits - 1) - 1
    d = unit(code(d, levels).astype(np.float32))
    f = o.cache / "models" / (o.model + "-" + cfg["revision"][:8])
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    # Use disjoint train strings to model a growing regression set; actual
    # transfer use earlier independent test-query replays, not these guards.
    maxguards = max(o.guards)
    esc, _, _ = sample(o.cache, maxguards + 70, 32, o.audit + 50 if o.audit else 32, test_offset=4000 if o.audit else 0)
    seen = {normalized_query(s) for s in q}
    fit = []
    for s in esc["fit"]["titles"]:
        key = normalized_query(s)
        if key not in seen:
            seen.add(key)
            fit.append(s)
        if len(fit) == maxguards:
            break
    if len(fit) < maxguards:
        raise ValueError("Not enough disjoint ESCI train strings")
    ckpt = f / "model.onnx"
    names = q + fit
    raw = raw_vectors(str(ckpt), tk, cfg, names, o.threads)
    codes = code(raw, levels)
    full = codes[:len(q)].astype(np.float32) @ d.T
    order = top500(full)
    profile = ("Retrospective analytic first isolated step with separately recorded physical replays."
               if o.physical else "Retrospective analytic first isolated step; no physical replay in this sweep.")
    out = {"model": o.model, "bits": o.bits, "wands_queries": len(q), "catalog_items": len(d),
           "profile": profile, "levels": {}}
    candidates = []
    for n in o.guards:
        keep = len(q) + n
        seen_targets = set()
        events = {"isolated_events_for_WANDS": 0, "membership_events": 0, "net_exact_increase": 0,
                  "positive_judgment_moves_without_exact_loss_or_irrelevant_increase": 0}
        for i, j, sign, room, delta in opportunities(raw[:keep], codes[:keep], levels):
            if i >= len(q):
                continue
            row = stable_top(full[i] + sign * d[:, j], 500)
            moves = score_counts(order[i], row, rel[i])
            net_e = moves["Exact_added"] - moves["Exact_removed"]
            net_i = moves["Irrelevant_added"] - moves["Irrelevant_removed"]
            clean = (net_e > 0 or net_i < 0) and net_i <= 0 and moves["Exact_removed"] == 0
            events["isolated_events_for_WANDS"] += 1
            events["membership_events"] += moves["total_added"] > 0
            events["net_exact_increase"] += net_e > 0
            events["positive_judgment_moves_without_exact_loss_or_irrelevant_increase"] += clean
            if clean:
                seen_targets.add(i)
                if n == maxguards:
                    candidates.append((net_e, net_i, room, i, j, delta, moves))
        events["distinct_queries_with_positive_events"] = len(seen_targets)
        out["levels"][str(n)] = events
        print(n, events, flush=True)
    if o.physical:
        import onnx
        audit = []
        for s in esc["test"]["titles"]:
            key = normalized_query(s)
            if key not in seen:
                seen.add(key)
                audit.append(s)
                if len(audit) >= o.audit:
                    break
        if o.audit and len(audit) < o.audit:
            raise ValueError("Insufficient reserved audit strings")
        audit0 = code(raw_vectors(str(ckpt), tk, cfg, audit, o.threads), levels) if o.audit else None
        proofs = []
        for ne, ni, room, i, j, delta, moves in sorted(candidates, key=lambda r: (-r[0], r[1], abs(r[5])))[:o.physical]:
            net = onnx.load(str(ckpt))
            _, actual = physical_beta(net, j, delta)
            proto = net.SerializeToString()
            encoded = code(raw_vectors(proto, tk, cfg, names, o.threads), levels)
            mask = np.arange(len(names)) != i
            physical = {"coordinate": j, "bias_delta": actual, "exact_unchanged_guard_codes": int(np.all(encoded[mask] == codes[mask], axis=1).sum()),
                        "number_of_guards": int(mask.sum()), "analytic": moves,
                        "physical": score_counts(order[i], stable_top(encoded[i].astype(np.float32) @ d.T, 500), rel[i])}
            if audit0 is not None:
                audit1 = code(raw_vectors(proto, tk, cfg, audit, o.threads), levels)
                bad = np.flatnonzero(np.any(audit0 != audit1, axis=1))
                if len(bad):
                    a = top500(unit(audit0[bad].astype(np.float32)) @ d.T)
                    b = top500(unit(audit1[bad].astype(np.float32)) @ d.T)
                    sets = sum(set(x) != set(y) for x, y in zip(a, b))
                else:
                    sets = 0
                physical["reserved_audit"] = {"size": len(audit), "code_rows_changed": len(bad), "top500_sets_changed": sets}
            print("physical", physical, flush=True)
            proofs.append(physical)
        out["physical"] = proofs
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--model", required=True, choices=["e5", "bge"])
    p.add_argument("--bits", type=int, required=True, choices=[6, 8, 10])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--guards", nargs="+", type=int, default=[0, 128, 512, 1024, 2048, 4096])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--physical", type=int, default=0)
    p.add_argument("--audit", type=int, default=0)
    run(p.parse_args())
