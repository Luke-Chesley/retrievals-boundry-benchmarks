"""Additional fit-only FFN shortlist rule based on guard rank margins."""
import numpy as np

from run import K, stable_top


def select(guess, guard, scores, doc, raw, activation, prenorm, gamma, eps, cap, budget):
    """Rank candidate coordinates by predicted crossings of each guard cutoff.

    This is only a proposal score. Competitors beyond the immediate 500/501
    pair can still change order, so use the full nonlinear replay afterward.
    """
    flat = guess.ravel()
    can = np.isfinite(flat) & (np.abs(flat) <= cap)
    choices = np.flatnonzero(can)
    if not len(choices):
        return choices
    proposal = flat[choices]
    n_cross = np.zeros(len(choices), dtype=np.int32)
    pressure = np.zeros(len(choices), dtype=np.float64)
    for i in guard:
        shortlist = stable_top(scores[i], K + 1)
        v = doc[shortlist[K - 1]] - doc[shortlist[K]]
        rawgap = max(0., float(v @ raw[i]))
        center = prenorm[i] - prenorm[i].mean(1, keepdims=True)
        std = np.sqrt((center**2).mean(1, keepdims=True) + eps)
        u = center / std
        res = v * gamma
        jac = (res - res.mean() - u * (u * res).mean(1, keepdims=True)) / std
        estimate = (activation[i].T @ jac / len(activation[i])).ravel()[choices] * proposal
        n_cross += (rawgap + estimate) < 0
        pressure += np.maximum(0., -estimate) / max(rawgap, 3e-4)
    ranking = np.lexsort((choices, np.abs(proposal), pressure, n_cross))
    return choices[ranking[:budget]]
