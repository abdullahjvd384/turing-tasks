"""Generator: storm type changes only at fast-run boundaries (type = a run of fast runs).
Every factor holds each value for at least m intervals.
coupled spec: ("coupled", type_visit_runs[j], levels[j], fast_dwell[j], fast_sd[j], fast_kind[j], type_probs)
  type_visit_runs[j]: mean number of fast runs per visit of type j (geometric)."""
import numpy as np
import gen
import gen4


def coupled_component(n, type_runs, levels, fast_dwells, fast_sds, fast_kinds, type_probs, m, rng):
    levels = np.asarray(levels, float)
    probs = np.asarray(type_probs, float)
    out = np.empty(n)
    types = np.empty(n, dtype=np.int64)
    t = 0
    j = rng.choice(len(levels), p=probs)
    runs_left = rng.geometric(1.0 / type_runs[j])
    while t < n:
        if runs_left == 0:
            j = rng.choice(len(levels), p=probs)
            runs_left = rng.geometric(1.0 / type_runs[j])
        L = m - 1 + rng.geometric(1.0 / max(fast_dwells[j] - m + 1, 1.0001))
        v = levels[j] + gen.law(fast_kinds[j], fast_sds[j])(1, rng)[0]
        out[t:t + L] = v
        types[t:t + L] = j
        t += L
        runs_left -= 1
    # centre the type levels at their realised mean
    return out - out.mean(), types


def simulate(n, xi, comps, m, rng, level=0.5):
    ls = np.full(n, level)
    meta = {}
    for c in comps:
        if c[0] == "redraw":
            _, dwell, kind, sd, kw = c
            ls = ls + gen4.redraw_component(n, dwell, kind, sd, m, rng)
        elif c[0] == "coupled":
            _, tr, lev, fd, fs, fk, tp = c
            z, types = coupled_component(n, tr, lev, fd, fs, fk, tp, m, rng)
            ls = ls + z
            meta["types"] = types
    return np.exp(ls) * gen.gpd(n, xi, rng), ls, meta
