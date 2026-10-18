"""Clock-time generator prototype: hourly record, wet hours only.
log s(h) = mu + sum_l Z_l(h); Z_l = Markov jump process in clock time (per-hour redraw prob 1/dwell_l)."""
import numpy as np


def law(kind, sd, **kw):
    if kind == "normal":
        return lambda m, rng: rng.normal(0, sd, m)
    if kind == "two":
        p = kw.get("p", 0.5)
        a = sd / np.sqrt(p * (1 - p))
        return lambda m, rng: np.where(rng.random(m) < p, a * (1 - p), -a * p)
    if kind == "exp":
        return lambda m, rng: sd * (rng.exponential(1.0, m) - 1.0)
    if kind == "unif":
        return lambda m, rng: rng.uniform(-sd * 3 ** 0.5, sd * 3 ** 0.5, m)
    raise ValueError(kind)


def wet_hours(n, rng, mean_spell=5.0, gap_short=(0.45, 2.5), gap_long=60.0):
    """alternating wet spells / dry gaps; returns clock hour of each wet hour (length n)."""
    hours = np.empty(n + 200, dtype=np.int64)
    k = 0
    h = 0
    p_short, mean_short = gap_short
    while k < n:
        L = 1 + rng.geometric(1.0 / mean_spell) - 1 if mean_spell > 1 else 1
        L = max(int(L), 1)
        L = min(L, n + 200 - k)
        hours[k:k + L] = h + np.arange(L)
        k += L
        h += L
        if rng.random() < p_short:
            g = 1 + rng.geometric(1.0 / mean_short) - 1
        else:
            g = 1 + int(rng.exponential(gap_long))
        h += max(int(g), 1)
    return hours[:n]


def jump_path(total_hours, dwell, draw, rng):
    change = rng.random(total_hours) < 1.0 / dwell
    change[0] = True
    idx = np.cumsum(change) - 1
    vals = draw(int(idx[-1]) + 1, rng)
    return vals, idx


def simulate(n, xi, levels, rng, mu=0.5, **wet_kw):
    hours = wet_hours(n, rng, **wet_kw)
    total = int(hours[-1]) + 1
    ls = np.full(n, mu)
    for dwell, kind, sd, kw in levels:
        vals, idx = jump_path(total, dwell, law(kind, sd, **kw), rng)
        ls = ls + vals[idx[hours]]
    u = rng.random(n)
    w = np.expm1(-xi * np.log(u)) / xi
    return hours, np.exp(ls) * w, ls
