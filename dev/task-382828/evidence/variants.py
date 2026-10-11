"""Estimator variants for calibration and controls (task #382828, v2).

All variants share the reference likelihood engine (solution/estimate.py) and differ only in the
modelling choices for the parts the task leaves open or that are easy to get wrong:
  scatter shape   'mix'   zero-mean two-component mixture, width-dependent fraction (reference)
                  'mix_alt' same with a separate scale for component 2 and other fraction knots
                  'fixed' one normal component (fixed shape; v1 reference)
  scatter spread  'flex' (log sigma piecewise linear, 5 knots), 'flex4', 'loglin', 'const'
  width function  'flex' (log density piecewise linear, 12 knots), 'flex9', 'gauss' (normal)
  distances       'malmquist' (p(r|cz) ∝ r^2 N(cz; r, sigma_v^2)), 'symmetric' (mu ~ N(mu(cz),
                  (5/ln10 sigma_v/cz)^2), no volume prior), 'exact' (mu = mu(cz))
"""
import math
import sys
from pathlib import Path

import numpy as np

try:                                    # staged next to a copy of the reference (controls)
    import oracle_core as E  # noqa: E402
except ImportError:                     # in the repository
    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / "tasks" / "task-382828" / "solution"))
    import estimate as E  # noqa: E402

VARIANTS = {
    "reference":       dict(shape="mix", scat="flex", prior="flex", dist="malmquist"),
    "mix_alt":         dict(shape="mix_alt", scat="flex4", prior="flex9", dist="malmquist"),
    "fixed_shape":     dict(shape="fixed", scat="flex", prior="flex", dist="malmquist"),
    "const_scatter":   dict(shape="fixed", scat="const", prior="flex", dist="malmquist"),
    "mix_cz_exact":    dict(shape="mix", scat="flex", prior="flex", dist="exact"),
    "fixed_cz_exact":  dict(shape="fixed", scat="flex", prior="flex", dist="exact"),
    "typical_careful": dict(shape="fixed", scat="loglin", prior="gauss", dist="symmetric"),
}


def nodes(cz, sigma_v, dist):
    if dist == "malmquist":
        return E.distance_nodes(cz, sigma_v)
    n = len(cz)
    off = np.arange(n + 1, dtype=np.int64)
    mu = 5 * np.log10(cz) + 15
    var = ((5 / math.log(10)) * sigma_v / cz) ** 2 if dist == "symmetric" else np.zeros(n)
    return off, mu, np.zeros(n), np.asarray(var, float)


class Variant(E.TFModel):
    def __init__(self, gal, meta, shape="mix", scat="flex", prior="flex", dist="malmquist"):
        frac = {"mix": E.FRAC_KNOTS, "mix_alt": (2.2, 2.5, 2.8), "fixed": None}[shape]
        sk = (2.05, 2.35, 2.65, 2.95) if scat == "flex4" else E.SCAT_KNOTS
        npk = 9 if prior == "flex9" else E.N_PRIOR_KNOTS
        super().__init__(gal, meta, scat_knots=sk, frac_knots=frac, n_prior_knots=npk,
                         sep_scale=(shape == "mix_alt"),
                         nodes=nodes(gal["cz"].to_numpy(float), float(meta["sigma_v"]), dist))
        if prior == "gauss":
            g = (self.G - 2.5) / 0.3
            self.B = np.stack([g, -0.5 * g * g], 1); self.nk = 2
        if scat == "loglin":
            self.S = np.stack([np.ones_like(self.G), self.G - 2.5], 1); self.ns = 2
        elif scat == "const":
            self.S = np.ones((len(self.G), 1)); self.ns = 1
        self.prior, self.scat = prior, scat

    def base_start(self, a0, b0):
        if self.prior == "gauss":
            g = (self.x.mean() - 2.5) / 0.3; s2 = (self.x.std() / 0.3) ** 2
            th = np.array([g / s2, 1.0 / s2])
        else:
            mx, sd = self.x.mean(), self.x.std()
            kc = (self.B * self.G[:, None]).sum(0) / self.B.sum(0)
            th = -0.5 * ((kc - mx) / (1.5 * sd)) ** 2
        c = np.full(self.ns, math.log(0.4))
        if self.scat == "loglin":
            c[1:] = 0.0
        return np.concatenate([[a0, b0], c, th])

    def bounds(self):
        bd = E.TFModel.bounds(self)
        if self.scat == "loglin":
            bd[3] = (-10.0, 10.0)
        if self.prior == "gauss":
            k = 2 + self.ns
            bd[k:k + 2] = [(-60.0, 60.0), (1e-3, 1e4)]
        return bd


def fit_variant(gal, meta, name):
    spec = VARIANTS[name]
    a0, b0 = E.quick_start(gal, meta)
    one = Variant(gal, meta, **{**spec, "shape": "fixed"})
    r1 = one.fit(one.base_start(a0, b0))
    if spec["shape"] == "fixed":
        return float(r1.x[0]), float(r1.x[1]), int(r1.nit), str(r1.message)
    v = Variant(gal, meta, **spec)
    best = None
    for p0 in E.mixture_starts(v, a0, b0, r1.x):
        r = v.fit(p0)
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(best.x[1]), int(best.nit), str(best.message)
