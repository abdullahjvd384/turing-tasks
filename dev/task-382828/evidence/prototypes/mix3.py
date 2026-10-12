"""Prototype: three-population zero-mean scatter (reference population, a fainter one and a
brighter one), each fraction a free function of line width (multinomial logit, piecewise linear on
knots), common spread sigma(eta). Uses the reference likelihood engine.

Parameters: a, b, c[ns], theta[nk], De >= 0 (faint offset), Db >= 0 (bright offset), phi_e[nf], phi_b[nf].
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import variants as V  # noqa: E402

E = V.E
SQRT2 = math.sqrt(2.0)


class TFModel3(E.TFModel):
    def __init__(self, gal, meta, frac_knots=E.FRAC_KNOTS, **kw):
        super().__init__(gal, meta, frac_knots=frac_knots, **kw)
        self.eng = E.Engine(self.x, self.sx, self.m, self.sm2, self.off, self.nmu, self.nlom, self.nvar,
                            self.mlim, self.G, ncomp=3, nthreads=E.NTHREADS, hL=E.H_TABLE_L, nV=E.N_TABLE_V)

    def split3(self, p):
        i = 2
        c = p[i:i + self.ns]; i += self.ns
        th = p[i:i + self.nk]; i += self.nk
        De, Db = p[i], p[i + 1]; i += 2
        phe = p[i:i + self.nf]; i += self.nf
        phb = p[i:i + self.nf]
        return p[0], p[1], c, th, De, Db, phe, phb

    def probs(self, phe, phb, F=None):
        F = self.F if F is None else F
        ze, zb = F @ phe, F @ phb
        m = np.maximum(0.0, np.maximum(ze, zb))
        e0, ee, eb = np.exp(-m), np.exp(ze - m), np.exp(zb - m)
        s = e0 + ee + eb
        return e0 / s, ee / s, eb / s

    def nll_grad(self, p):
        a, b, c, th, De, Db, phe, phb = self.split3(p)
        lw = self.B @ th
        lw = lw - np.logaddexp.reduce(lw)
        wg = np.exp(lw)
        sg2 = np.exp(2.0 * (self.S @ c))
        p0, pe, pb = self.probs(phe, phb)
        mean = pe * De - pb * Db
        w = np.stack([wg * p0, wg * pe, wg * pb])
        dm = np.stack([-mean, De - mean, -Db - mean])
        s2 = np.stack([sg2, sg2, sg2])
        ll, ga, gb, gw, gd, gs2 = self.eng.evaluate(a, b, w, dm, s2)
        gds = gd.sum(0)
        dwg = p0 * gw[0] + pe * gw[1] + pb * gw[2]
        d0 = wg * gw[0]
        de = wg * gw[1] - De * gds
        db = wg * gw[2] + Db * gds
        avg = p0 * d0 + pe * de + pb * db
        dphe = self.F.T @ (pe * (de - avg))
        dphb = self.F.T @ (pb * (db - avg))
        dDe = float((gd[1] - pe * gds).sum())
        dDb = float(-(gd[2] - pb * gds).sum())
        dc = self.S.T @ (gs2.sum(0) * 2.0 * sg2)
        q = dwg * wg
        dth = self.B.T @ q - q.sum() * (self.B.T @ wg)
        return -ll, -np.concatenate([[ga, gb], dc, dth, [dDe, dDb], dphe, dphb])

    def bounds(self):
        return ([(None, None), (None, None)] + [(math.log(0.03), math.log(3.0))] * self.ns + [(-60.0, 60.0)] * self.nk
                + [(0.0, 3.0), (0.0, 3.0)] + [(-8.0, 8.0)] * (2 * self.nf))

    def quantiles(self, p):
        a, b, c, th, De, Db, phe, phb = self.split3(p)
        out = []
        for e in E.QUANTILE_ETAS:
            sig = math.exp(float(np.interp(e, self.G, self.S @ c)))
            F1 = np.array([[float(np.interp(e, self.G, self.F[:, k])) for k in range(self.nf)]])
            p0, pe, pb = (float(v[0]) for v in self.probs(phe, phb, F1))
            mean = pe * De - pb * Db
            out.append([E.mixture_quantile(q, (p0, pe, pb), (-mean, De - mean, -Db - mean), (sig, sig, sig))
                        for q in E.QUANTILE_PROBS])
        return out


def starts3(model, core, two=None):
    """Deterministic starts: the bright population concentrated at low widths, the faint one from
    the two-population fit (or rising with width)."""
    k = 2 + model.ns + model.nk
    nf = model.nf
    out = []
    if two is not None:
        De2, phi2 = two[k], two[k + 1:k + 1 + nf]
        for phb, Db in ((np.linspace(0.0, -5.0, nf), 0.8), (np.full(nf, -2.0), 0.8)):
            out.append(np.concatenate([two[:k], [max(De2, 0.3), Db], phi2, phb]))
    for phe, phb in ((np.linspace(-2.0, 2.0, nf), np.linspace(0.0, -5.0, nf)), (np.zeros(nf), np.full(nf, -2.0))):
        out.append(np.concatenate([core, [0.8, 0.8], phe, phb]))
    return out


def fit3(gal, meta, frac_knots=E.FRAC_KNOTS, verbose=False):
    """Staged fit: one population, two populations (reference), three populations. Returns a dict
    with the estimates and the minimised negative log-likelihood of each stage."""
    a0, b0 = E.quick_start(gal, meta)
    one = E.TFModel(gal, meta, frac_knots=None)
    r1 = one.fit(one.start(a0, b0))
    nodes = (one.off, one.nmu, one.nlom, one.nvar)
    two = E.TFModel(gal, meta, frac_knots=frac_knots, nodes=nodes)
    b2 = None
    for p0 in E.mixture_starts(two, a0, b0, r1.x):
        r = two.fit(p0)
        if b2 is None or r.fun < b2.fun:
            b2 = r
    m3 = TFModel3(gal, meta, frac_knots=frac_knots, nodes=nodes)
    b3 = None
    for p0 in starts3(m3, r1.x, b2.x):
        r = m3.fit(p0)
        if verbose:
            print("  start3 nll", round(r.fun, 2), "De Db", np.round(m3.split3(r.x)[4:6], 3), "nit", r.nit, flush=True)
        if b3 is None or r.fun < b3.fun:
            b3 = r
    n = len(gal)
    k1, k2, k3 = len(r1.x), len(b2.x), len(b3.x)
    bic = {1: 2 * r1.fun + k1 * math.log(n), 2: 2 * b2.fun + k2 * math.log(n), 3: 2 * b3.fun + k3 * math.log(n)}
    return dict(nll=(r1.fun, b2.fun, b3.fun), bic=bic,
                two=(float(b2.x[0]), float(b2.x[1]), E.scatter_quantiles(two, b2.x)),
                three=(float(b3.x[0]), float(b3.x[1]), m3.quantiles(b3.x)), model3=m3, x3=b3.x)


if __name__ == "__main__":      # gradient check on a development survey
    import json
    import pandas as pd
    T = HERE.parents[3] / "tasks" / "task-382828" / "environment" / "data" / "survey_2"
    gal = pd.read_csv(T / "galaxies.csv").iloc[:3000]; meta = json.loads((T / "survey.json").read_text())
    m = TFModel3(gal, meta)
    a0, b0 = E.quick_start(gal, meta)
    rng = np.random.default_rng(1)
    p = np.concatenate([m.start(a0, b0, core=None)[:2 + m.ns + m.nk], [0.7, 0.9], rng.normal(0, 1, m.nf), rng.normal(-1, 1, m.nf)])
    p[2:2 + m.ns] += rng.normal(0, 0.1, m.ns)
    f0, g0 = m.nll_grad(p)
    worst = 0.0
    for i in list(range(0, 2 + m.ns)) + list(range(2 + m.ns + m.nk - 2, len(p))):
        h = 1e-5; pp = p.copy(); pp[i] += h; pm = p.copy(); pm[i] -= h
        fd = (m.nll_grad(pp)[0] - m.nll_grad(pm)[0]) / (2 * h)
        worst = max(worst, abs(fd - g0[i]) / (1 + abs(fd)))
        print(i, round(fd, 5), round(g0[i], 5))
    print("worst relative gradient error", worst)
