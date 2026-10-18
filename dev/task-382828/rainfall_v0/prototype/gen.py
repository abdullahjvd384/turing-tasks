import numpy as np


def jump_component(n, dwell, draw, rng):
    """Markov jump: at each step redraw with prob 1/dwell."""
    change = rng.random(n) < 1.0 / dwell
    change[0] = True
    idx = np.cumsum(change) - 1
    vals = draw(idx[-1] + 1, rng)
    return vals[idx]


def law(kind, sd, **kw):
    if kind == "normal":
        return lambda m, rng: rng.normal(0, sd, m)
    if kind == "two":      # two-point, prob p of the high value
        p = kw.get("p", 0.3)
        a = sd / np.sqrt(p * (1 - p))
        return lambda m, rng: np.where(rng.random(m) < p, a * (1 - p), -a * p)
    if kind == "exp":      # right-skewed (shifted exponential)
        return lambda m, rng: sd * (rng.exponential(1.0, m) - 1.0)
    if kind == "nexp":     # left-skewed
        return lambda m, rng: -sd * (rng.exponential(1.0, m) - 1.0)
    if kind == "unif":
        return lambda m, rng: rng.uniform(-sd * 3 ** 0.5, sd * 3 ** 0.5, m)
    if kind == "four":     # symmetric 4-point law with the given sd
        c = sd / np.sqrt(1.05)
        return lambda m, rng: c * rng.choice(np.array([-1.5, -0.5, 0.5, 1.5]), m, p=[0.2, 0.3, 0.3, 0.2])
    if kind == "three":
        return lambda m, rng: sd * np.sqrt(1.5) * rng.choice([-1.0, 0.0, 1.0], m)
    raise ValueError(kind)


def gpd(n, xi, rng):
    u = rng.random(n)
    return np.expm1(-xi * np.log(u)) / xi


def simulate(n, xi, comps, rng, level=0.5):
    """comps: list of (dwell, kind, sd, kwargs)"""
    ls = np.full(n, level)
    for dwell, kind, sd, kw in comps:
        ls = ls + jump_component(n, dwell, law(kind, sd, **kw), rng)
    return np.exp(ls) * gpd(n, xi, rng), ls
