"""gen3 with minimum run lengths: every run of every factor lasts m + Geometric intervals (mean = dwell).
A fast run of the coupled block is NOT cut by a type change: its value came from the law of the type
current at its start and persists to the end of the run."""
import numpy as np
import gen


def runs_mask(n, dwell, m, rng):
    """boolean change mask with runs of length m - 1 + Geom(p) (mean = dwell); the first interval is a change"""
    p = 1.0 / max(dwell - m + 1, 1.0001)
    change = np.zeros(n, dtype=bool)
    t = 0
    while t < n:
        change[t] = True
        t += m - 1 + rng.geometric(p)
    return change


def redraw_component(n, dwell, kind, sd, m, rng):
    change = runs_mask(n, dwell, m, rng)
    idx = np.cumsum(change) - 1
    vals = gen.law(kind, sd)(int(idx[-1]) + 1, rng)
    return vals[idx]


def coupled_component(n, type_dwell, levels, fast_dwells, fast_sds, fast_kinds, type_probs, m, rng):
    levels = np.asarray(levels, float)
    levels = levels - (np.asarray(type_probs) * levels).sum()
    tchange = runs_mask(n, type_dwell, m, rng)
    tidx = np.cumsum(tchange) - 1
    types = rng.choice(len(levels), size=int(tidx[-1]) + 1, p=type_probs)[tidx]
    out = levels[types].copy()
    fchange = np.zeros(n, dtype=bool)
    t = 0
    while t < n:
        fchange[t] = True
        j = types[t]
        t += m - 1 + rng.geometric(1.0 / max(fast_dwells[j] - m + 1, 1.0001))
    fidx = np.cumsum(fchange) - 1
    start_types = types[fchange]
    vals = np.empty(int(fidx[-1]) + 1)
    for j in range(len(levels)):
        mk = start_types == j
        if mk.any():
            vals[mk] = gen.law(fast_kinds[j], fast_sds[j])(int(mk.sum()), rng)
    return out + vals[fidx], types


def simulate(n, xi, comps, m, rng, level=0.5):
    ls = np.full(n, level)
    meta = {}
    for c in comps:
        if c[0] == "redraw":
            _, dwell, kind, sd, kw = c
            ls = ls + redraw_component(n, dwell, kind, sd, m, rng)
        elif c[0] == "coupled":
            _, td, lev, fd, fs, fk, tp = c
            z, types = coupled_component(n, td, lev, fd, fs, fk, tp, m, rng)
            ls = ls + z
            meta["types"] = types
    return np.exp(ls) * gen.gpd(n, xi, rng), ls, meta
