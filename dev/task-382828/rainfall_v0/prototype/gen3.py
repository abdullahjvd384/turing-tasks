"""Generator with coupled storm-type / fast dynamics (index time = consecutive wet intervals).

Components of log s_t:
  ("redraw", dwell, kind, sd, kw)                 independent Markov-jump component (as gen.py)
  ("coupled", type_dwell, levels, fast_dwells, fast_sds, fast_kinds, type_probs)
       slow type regime j (redraw w.p. 1/type_dwell from type_probs); level offset levels[j];
       fast component redrawn w.p. 1/fast_dwells[j] from a law with sd fast_sds[j];
       the fast component is also redrawn when the type changes.
"""
import numpy as np
import gen


def coupled_component(n, type_dwell, levels, fast_dwells, fast_sds, fast_kinds, type_probs, rng):
    levels = np.asarray(levels, float)
    levels = levels - (np.asarray(type_probs) * levels).sum()      # mean-zero offsets
    tchange = rng.random(n) < 1.0 / type_dwell
    tchange[0] = True
    tidx = np.cumsum(tchange) - 1
    types = rng.choice(len(levels), size=int(tidx[-1]) + 1, p=type_probs)[tidx]
    out = levels[types].copy()
    # fast part: redraw prob depends on the current type; forced redraw at type changes
    u = rng.random(n)
    fchange = u < (1.0 / np.asarray(fast_dwells, float))[types]
    fchange |= tchange
    fidx = np.cumsum(fchange) - 1
    nf = int(fidx[-1]) + 1
    # draw each fast value from the law of the type current at its start
    start_types = types[fchange]
    vals = np.empty(nf)
    for j in range(len(levels)):
        m = start_types == j
        if m.any():
            vals[m] = gen.law(fast_kinds[j], fast_sds[j])(int(m.sum()), rng)
    return out + vals[fidx], types


def simulate(n, xi, comps, rng, level=0.5):
    ls = np.full(n, level)
    meta = {}
    for c in comps:
        if c[0] == "redraw":
            _, dwell, kind, sd, kw = c
            ls = ls + gen.jump_component(n, dwell, gen.law(kind, sd, **kw), rng)
        elif c[0] == "coupled":
            _, td, lev, fd, fs, fk, tp = c
            z, types = coupled_component(n, td, lev, fd, fs, fk, tp, rng)
            ls = ls + z
            meta["types"] = types
        else:
            raise ValueError(c[0])
    return np.exp(ls) * gen.gpd(n, xi, rng), ls, meta
