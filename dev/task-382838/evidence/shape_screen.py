"""Screen candidate latency shapes for the hidden files of #382838 (v6b): stated restrictions with margin
(unimodal, |f'| <= 0.2 on (0, 21), |f''| <= 0.25 on [1, 20]) and the population best fit (KL projection,
conditioned on (0, 21]) of each two-parameter family (lognormal / gamma / Weibull / log-logistic): its median and
q95 miss, in units of the tolerances 0.30 / 0.50. The "score" of a shape is the smallest, over the four families,
of max(|median miss| / 0.30, |q95 miss| / 0.50): every family misses one of the two by at least score x tolerance.

usage: python shape_screen.py search <type> <n> <seed>      random search of lognormal mixtures of one type
       python shape_screen.py check '<components json>'      one candidate [[w, median, sigma], ...]
"""
import json
import sys

import numpy as np
import os

from scipy import optimize, special, stats

TOP = 21.0
X = np.linspace(0.0, TOP, 2101)[1:-1]
DX = X[1] - X[0]
TOL_M, TOL_Q = 0.30, 0.50
K_MAX, C_MAX = 0.2, 0.25
TILT = os.environ.get("TILT", "1") == "1"


def comp_pdf(c, x):
    """[w, median, sigma] lognormal, or ["box", w, a, b, s]: uniform on [a, b] convolved with N(0, s^2)."""
    if c[0] == "box":
        _, w, a, b, s = c
        return w * (special.ndtr((x - a) / s) - special.ndtr((x - b) / s)) / (b - a)
    return c[0] * stats.lognorm(s=c[2], scale=c[1]).pdf(x)


def mix(comps):
    xx = np.linspace(0.0, TOP, 42001)[1:]
    tot = sum(comp_pdf(c, xx) for c in comps).sum() * (xx[1] - xx[0])
    return sum(comp_pdf(c, X) for c in comps) / tot


def quant(f, q):
    F = np.cumsum(f) * DX
    F = F / F[-1]
    return float(np.interp(q, F, X))


def restrictions(f):
    fp = np.gradient(f, DX)
    fpp = np.gradient(fp, DX)
    slope = np.abs(fp).max()
    curv = np.abs(fpp[(X >= 1) & (X <= 20)]).max()
    step = np.diff(f)
    d = np.sign(step[np.abs(step) > 1e-10])
    uni = np.count_nonzero(np.diff(d)) == 1
    return slope, curv, uni


FAM = {
    "lognormal": lambda p: stats.lognorm(s=np.exp(p[1]), scale=np.exp(p[0])),
    "gamma": lambda p: stats.gamma(a=np.exp(p[0]), scale=np.exp(p[1])),
    "weibull": lambda p: stats.weibull_min(c=np.exp(p[0]), scale=np.exp(p[1])),
    "loglogistic": lambda p: stats.fisk(c=np.exp(p[0]), scale=np.exp(p[1])),
}


LOGPDF = {
    "lognormal": lambda lx, a, b: -lx - b - 0.5 * ((lx - a) / np.exp(b)) ** 2,
    "gamma": lambda lx, a, b: (np.exp(a) - 1) * lx - np.exp(lx - b) - special.gammaln(np.exp(a)) - np.exp(a) * b,
    "weibull": lambda lx, a, b: a + (np.exp(a) - 1) * (lx - b) - b - np.exp(np.exp(a) * (lx - b)),
    "loglogistic": lambda lx, a, b: a - lx + np.exp(a) * (lx - b) - 2 * np.log1p(np.exp(np.exp(a) * (lx - b))),
}
LX = np.log(X)


def fitted(fam, p, tilt):
    lg = LOGPDF[fam](LX, p[0], p[1]) + (p[2] * X if tilt else 0.0)
    lg = lg - lg.max()
    g = np.exp(lg)
    return g / (g.sum() * DX)


def project(f, fam, med, sd, tilt=TILT):
    """Population best fit of the family (times exp(r x) when tilt: the free growth curve absorbs a tilt)."""
    def nll(p):
        g = fitted(fam, p, tilt)
        return -np.sum(f * np.log(np.maximum(g, 1e-300))) * DX
    m, s = np.log(med), sd / med
    starts = {"lognormal": [m, np.log(s)], "gamma": [np.log(1 / s ** 2), np.log(med * s ** 2)],
              "weibull": [np.log(1.2 / s), np.log(med / np.log(2) ** (s / 1.2))], "loglogistic": [np.log(1.8 / s), m]}
    best = None
    for d in (0.0, 0.3, -0.3):
        st = list(np.array(starts[fam]) + [d, 0.0]) + ([0.0] if tilt else [])
        r = optimize.minimize(nll, st, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-12, maxiter=6000))
        if best is None or r.fun < best.fun:
            best = r
    g = fitted(fam, best.x, tilt)
    return quant(g, 0.5), quant(g, 0.95)


def evaluate(comps):
    f = mix(comps)
    slope, curv, uni = restrictions(f)
    med, q95 = quant(f, 0.5), quant(f, 0.95)
    mean = np.sum(X * f) * DX
    sd = np.sqrt(np.sum((X - mean) ** 2 * f) * DX)
    miss = {}
    for fam in FAM:
        m, q = project(f, fam, med, sd)
        miss[fam] = (m - med, q - q95)
    score = min(max(abs(a) / TOL_M, abs(b) / TOL_Q) for a, b in miss.values())
    return dict(comps=comps, median=med, q95=q95, slope=slope, curv=curv, unimodal=bool(uni), score=score,
                miss={k: [round(a, 3), round(b, 3)] for k, (a, b) in miss.items()})


def draw(kind, rng):
    if kind == "far":          # body + far right shoulder (2-2.6 x the body median)
        m1 = rng.uniform(3.6, 6.0); s1 = rng.uniform(0.2, 0.34)
        return [[1.0, m1, s1], [rng.uniform(0.18, 0.34), m1 * rng.uniform(2.0, 2.6), rng.uniform(0.18, 0.32)]]
    if kind == "far3":         # body + mid shoulder + far shoulder
        m1 = rng.uniform(3.6, 5.5); s1 = rng.uniform(0.2, 0.32)
        return [[1.0, m1, s1], [rng.uniform(0.1, 0.3), m1 * rng.uniform(1.4, 1.8), rng.uniform(0.15, 0.25)],
                [rng.uniform(0.12, 0.3), m1 * rng.uniform(2.1, 2.7), rng.uniform(0.15, 0.28)]]
    if kind == "box_r":        # body + flat shelf on the right ending in a cliff
        m1 = rng.uniform(3.5, 6.0)
        return [[1.0, m1, rng.uniform(0.15, 0.32)],
                ["box", rng.uniform(0.15, 0.6), m1 * rng.uniform(0.7, 1.1), m1 * rng.uniform(1.8, 2.6), rng.uniform(0.35, 0.8)]]
    if kind == "box_l":        # shelf on the left + body
        m2 = rng.uniform(5.5, 9.0)
        return [["box", rng.uniform(0.2, 0.8), rng.uniform(0.5, 2.5), m2 * rng.uniform(0.9, 1.1), rng.uniform(0.35, 0.8)],
                [1.0, m2, rng.uniform(0.10, 0.22)]]
    if kind == "box_lr":       # shelves on both sides
        m = rng.uniform(4.5, 7.0)
        return [["box", rng.uniform(0.1, 0.5), rng.uniform(1.0, 3.0), m, rng.uniform(0.35, 0.8)],
                [1.0, m, rng.uniform(0.12, 0.25)],
                ["box", rng.uniform(0.1, 0.5), m, m * rng.uniform(1.6, 2.3), rng.uniform(0.35, 0.8)]]
    if kind == "right":        # main body + far right shoulder
        m1 = rng.uniform(3.8, 6.0); s1 = rng.uniform(0.18, 0.35)
        return [[1.0, m1, s1], [rng.uniform(0.10, 0.30), m1 * rng.uniform(1.6, 2.3), rng.uniform(0.12, 0.28)]]
    if kind == "left":         # early shoulder + main body
        m2 = rng.uniform(6.0, 9.0); s2 = rng.uniform(0.12, 0.25)
        return [[rng.uniform(0.15, 0.4), m2 * rng.uniform(0.4, 0.65), rng.uniform(0.2, 0.45)], [1.0, m2, s2]]
    if kind == "flat":         # broad flat top, two equal bodies
        m1 = rng.uniform(3.5, 5.5); s = rng.uniform(0.12, 0.25)
        return [[1.0, m1, s], [rng.uniform(0.6, 1.4), m1 * rng.uniform(1.4, 1.9), s * rng.uniform(0.6, 1.0)]]
    if kind == "three":        # body + shoulder + far tail bump
        m1 = rng.uniform(3.8, 5.5)
        return [[1.0, m1, rng.uniform(0.18, 0.3)], [rng.uniform(0.2, 0.6), m1 * rng.uniform(1.35, 1.7), rng.uniform(0.12, 0.25)],
                [rng.uniform(0.05, 0.2), m1 * rng.uniform(2.0, 2.6), rng.uniform(0.1, 0.2)]]
    raise ValueError(kind)


def ok(r, km=0.17, cm=0.21):
    return r["unimodal"] and r["slope"] <= km and r["curv"] <= cm and 3.5 <= r["median"] <= 9 and 11.8 <= r["q95"] <= 13.3


if __name__ == "__main__":
    if sys.argv[1] == "check":
        print(json.dumps(evaluate(json.loads(sys.argv[2]))))
    else:
        kind, n, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        rng = np.random.default_rng(seed)
        res = []
        for _ in range(n):
            c = draw(kind, rng)
            f = mix(c)
            s, cv, u = restrictions(f)
            if not (u and s <= 0.17 and cv <= 0.21):
                continue
            r = evaluate([[v if isinstance(v, str) else round(v, 3) for v in cc] for cc in c])
            if ok(r):
                res.append(r)
        res.sort(key=lambda r: -r["score"])
        for r in res[:8]:
            print(json.dumps(r), flush=True)
